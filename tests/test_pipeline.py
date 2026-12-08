import pytest

from eqrole.agent.pipeline import PipelineError
from eqrole.schemas import Overrides, PlanPatch, TTSBinding, VoiceHint
from eqrole.speech.audio_utils import read_wav, write_wav

from .conftest import FakeLLM, default_analyze_payload, speech_like


def test_text_turn_strategy_mode(pipeline, fakes, store):
    inst = pipeline.create_instance("study_buddy", scenario_id="comfort_exam_fail")
    turn = pipeline.run_turn(inst.id, text="高数考了 52 分……")
    assert fakes["llm"].kinds() == ["analyze", "generate"]
    v = turn.variants[0]
    assert v.plan.primary == "comfort" and v.reply_text
    assert turn.perception.top_intent().label == "seek_support"
    assert turn.voice_evidence is None
    assert {"analyze", "generate", "memory"} <= set(v.latency_ms)
    # 配音导演（LLM）预先生成了配音脚本，并经过校验：强度收敛到 0.6，非语言声音最多 1 个
    script = store.get_variant(v.id).speech_script
    assert script.director == "llm" and script.response_strategy[0] == "comfort"
    assert all(sg.emotion_intensity <= 0.6 for sg in script.segments)
    assert sum(1 for sg in script.segments if sg.nonverbal) <= 1
    assert v.guard.action == "pass" and v.memory_trace.mode == "layered"
    saved = store.get_instance(inst.id)
    assert saved.turns[0].selected_variant().id == v.id


def test_direct_mode_is_single_call_baseline(pipeline, fakes):
    inst = pipeline.create_instance("study_buddy", mode="direct")
    turn = pipeline.run_turn(inst.id, text="我决定今晚通宵")
    assert fakes["llm"].kinds() == ["direct"]
    v = turn.variants[0]
    assert v.plan is None and turn.perception is None
    assert inst.tts.director == "plain"  # 直接模式默认不导演（基线）
    script = pipeline.store.get_variant(v.id).speech_script
    assert script.director == "plain" and len(script.segments) == 1


def test_history_uses_selected_replies(pipeline, fakes):
    inst = pipeline.create_instance("study_buddy")
    pipeline.run_turn(inst.id, text="第一句")
    fakes["llm"].reply = "第二个回复。"
    pipeline.run_turn(inst.id, text="第二句")
    contents = [m["content"] for m in fakes["llm"].last("generate")]
    assert "第一句" in contents and "听起来这次真的挺打击人的。" in contents


def test_scenario_voice_hint(pipeline):
    inst = pipeline.create_instance("study_buddy", scenario_id="mixed_says_fine")
    hint = VoiceHint.model_validate({"ser_scores": [{"label": "sad", "prob": 0.55}, {"label": "neutral", "prob": 0.3}],
                                     "asr_emotion": "neutral"})
    turn = pipeline.run_turn(inst.id, text="没事啊，我挺好的", voice_hint=hint)
    ev = turn.voice_evidence
    assert ev.simulated and ev.agreement == "disagree"
    unc = turn.perception.uncertainties
    assert any("不一致" in u for u in unc) and any("没事" in u for u in unc)


def test_audio_turn_runs_asr_ser_prosody(pipeline, fakes, settings):
    inst = pipeline.create_instance("study_buddy")
    wav = write_wav(speech_like(2.0, 48000), 48000)
    turn = pipeline.run_turn(inst.id, audio=wav)
    assert turn.user_text == fakes["asr"].text
    ev = turn.voice_evidence
    assert set(ev.sources) == {"emotion2vec", "asr_emotion", "prosody"}
    assert ev.prosody.pause_ratio > 0.1
    saved = settings.audio_dir / turn.user_audio_path
    x, sr = read_wav(saved.read_bytes())
    assert sr == 16000 and fakes["ser"].paths == [saved]


def test_bad_audio_rejected(pipeline):
    inst = pipeline.create_instance("study_buddy")
    with pytest.raises(PipelineError):
        pipeline.run_turn(inst.id, audio=b"not a wav")
    with pytest.raises(PipelineError):
        pipeline.run_turn(inst.id, text="   ")


def test_regenerate_with_pinned_strategy(pipeline, fakes, store):
    inst = pipeline.create_instance("study_buddy")
    turn = pipeline.run_turn(inst.id, text="我决定今晚通宵")
    v2 = pipeline.regenerate(turn.id, Overrides(strategy="disagree"))
    assert fakes["llm"].kinds()[-2:] == ["replan", "generate"]
    assert v2.plan.primary == "disagree" and v2.plan.pinned
    assert v2.overrides.strategy == "disagree"
    t = store.get_turn(turn.id)
    assert len(t.variants) == 2 and t.selected_variant_id == v2.id


def test_regenerate_with_intent_correction(pipeline, fakes, store):
    inst = pipeline.create_instance("study_buddy")
    turn = pipeline.run_turn(inst.id, text="考砸了")
    pipeline.regenerate(turn.id, Overrides(intent="seek_advice"))
    p = store.get_turn(turn.id).perception
    assert p.corrected_by_user and p.top_intent().label == "seek_advice" and p.top_intent().confidence == 1.0
    assert "意图已由用户更正" in fakes["llm"].last("replan")[-1]["content"]


def test_regenerate_plan_patch_without_llm_replan(pipeline, fakes):
    inst = pipeline.create_instance("study_buddy")
    turn = pipeline.run_turn(inst.id, text="考砸了")
    v = pipeline.regenerate(turn.id, Overrides(plan_patch=PlanPatch(key_points=["先说自己也挂过科"]),
                                               extra_instruction="更简短"))
    assert fakes["llm"].kinds()[-1] == "generate" and "replan" not in fakes["llm"].kinds()
    assert v.plan.key_points == ["先说自己也挂过科"]
    gen_system = fakes["llm"].last("generate")[0]["content"]
    assert "更简短" in gen_system and "先说自己也挂过科" in gen_system


def test_regenerate_direct_turn_in_strategy_mode(pipeline, fakes):
    inst = pipeline.create_instance("study_buddy", mode="direct")
    turn = pipeline.run_turn(inst.id, text="考砸了")
    v = pipeline.regenerate(turn.id, Overrides(mode="strategy"))
    assert v.mode == "strategy" and v.plan is not None
    assert fakes["llm"].kinds() == ["direct", "analyze", "generate"]


def test_synthesize_with_director_script(pipeline, fakes, settings):
    inst = pipeline.create_instance("study_buddy")
    turn = pipeline.run_turn(inst.id, text="考砸了")
    v, info = pipeline.synthesize(turn.variants[0].id)
    assert (settings.audio_dir / v.audio_path).exists()
    assert info["engine"] == "fake" and info["sample_rate"] == 24000 and "tts" in v.latency_ms
    sent = fakes["workers"].worker_payloads()[-1]
    assert sent["voice"] == "tone_a" and "语气关切" in sent["instruct"]
    assert v.render.segments and v.speech_script.director == "llm"


def test_synthesize_with_user_edited_script(pipeline, fakes):
    inst = pipeline.create_instance("study_buddy")
    turn = pipeline.run_turn(inst.id, text="考砸了")
    script = pipeline.get_script(turn.variants[0].id)
    edited = script.model_copy(deep=True)
    edited.segments[0].style = "轻快一点，带点哭腔"
    edited.segments[0].emotion_intensity = 0.9
    v, _ = pipeline.synthesize(turn.variants[0].id, edited)
    assert v.speech_script.director == "user" and v.speech_script.segments[0].emotion_intensity == 0.6
    assert "哭腔" not in v.speech_script.segments[0].style
    tampered = script.model_copy(deep=True)
    tampered.segments[0].text = "完全不同的话"
    with pytest.raises(PipelineError, match="改动了回复文字"):
        pipeline.synthesize(turn.variants[0].id, tampered)


def test_safety_path(settings, catalog, store, fakes, tts):
    from eqrole.agent.pipeline import Pipeline

    fakes["llm"] = FakeLLM(default_analyze_payload(primary="listen"))
    pl = Pipeline(settings, catalog, store, llm=fakes["llm"], tts=tts, build_ser_from_settings=False)
    inst = pl.create_instance("study_buddy")
    turn = pl.run_turn(inst.id, text="有时候觉得活着没意思")
    assert turn.variants[0].plan.primary == "safety"
    assert turn.perception.risk_flags
    assert "12356" in fakes["llm"].last("generate")[0]["content"]  # 求助渠道来自角色卡


# ---------------------------------------------------------------- 角色实例
def test_instance_freezes_card_and_tts_binding(pipeline, catalog, fakes):
    binding = TTSBinding(engine="fake", voice_id="tone_b", base_style="说话轻快一些，带点哭腔", base_speed=1.1,
                         director="rules")
    inst = pipeline.create_instance("study_buddy", label="小舟 B", tts=binding)
    assert inst.label == "小舟 B" and inst.tts.voice_id == "tone_b" and inst.tts.director == "rules"
    assert "哭腔" not in inst.tts.base_style  # 基础风格也会过滤
    # 之后改角色卡（YAML）不影响已经创建的实例
    catalog.roles["study_buddy"].persona = "完全不同的人设"
    turn = pipeline.run_turn(inst.id, text="你好")
    assert "完全不同的人设" not in fakes["llm"].last("generate")[0]["content"]
    v, _ = pipeline.synthesize(turn.variants[0].id)
    assert fakes["workers"].worker_payloads()[-1]["voice"] == "tone_b"
    assert v.speech_script.director == "rules"


def test_same_card_multiple_instances_are_independent(pipeline, store):
    a = pipeline.create_instance("study_buddy")
    b = pipeline.create_instance("study_buddy")
    pipeline.run_turn(a.id, text="只跟 A 说的话")
    assert a.id != b.id and a.canary != b.canary
    assert len(store.get_instance(a.id).turns) == 1 and store.get_instance(b.id).turns == []


def test_invalid_bindings_rejected(pipeline):
    for binding, msg in [(TTSBinding(engine="nope", voice_id="x"), "未知 TTS 引擎"),
                         (TTSBinding(engine="fake", voice_id="nobody"), "没有音色"),
                         (TTSBinding(engine="voxcpm2", voice_id="missing"), "还没有参考音频")]:
        with pytest.raises(PipelineError, match=msg):
            pipeline.create_instance("study_buddy", tts=binding)
    inst = pipeline.create_instance("study_buddy", tts=TTSBinding(engine="voxcpm2", voice_id="xiaozhou_f"))
    assert inst.tts.engine == "voxcpm2"


def test_default_binding_uses_card_defaults(pipeline):
    inst = pipeline.create_instance("study_buddy", mode="strategy")
    assert inst.tts.engine == "fake" and inst.tts.voice_id == "tone_a" and inst.tts.director == "llm"
    assert "亲切自然" in inst.tts.base_style


def test_delete_instance_removes_audio(pipeline, settings, store):
    inst = pipeline.create_instance("study_buddy")
    turn = pipeline.run_turn(inst.id, audio=write_wav(speech_like(1.0), 16000))
    v, _ = pipeline.synthesize(turn.variants[0].id)
    files = [settings.audio_dir / turn.user_audio_path, settings.audio_dir / v.audio_path]
    assert all(f.exists() for f in files)
    pipeline.delete_instance(inst.id)
    assert not any(f.exists() for f in files)
    assert store.list_instances() == []


def test_voice_preview_is_cached(pipeline, fakes, settings):
    b = TTSBinding(engine="fake", voice_id="tone_b")
    url1, info1 = pipeline.preview_voice("study_buddy", b)
    url2, info2 = pipeline.preview_voice("study_buddy", b)
    assert url1 == url2 and not info1["cached"] and info2["cached"] and len(fakes["workers"].worker_payloads()) == 1
    assert (settings.audio_dir / url1).exists()
