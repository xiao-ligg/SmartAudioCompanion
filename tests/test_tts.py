import json
import socket
import sys

import httpx
import numpy as np
import pytest
import yaml

from eqrole.config import PROJECT_ROOT
from eqrole.director.rules import plain_script, rule_script, split_sentences
from eqrole.director.validate import ScriptInvalid, validate_script
from eqrole.schemas import SegmentCue, SpeechScript, SpeechSegment, StrategyPlan, TTSBinding, VoiceStyle
from eqrole.speech.audio_utils import pcm16_to_wav, read_wav
from eqrole.speech.base import TTSError
from eqrole.speech.engines.adapters import emo_vector, fish_text
from eqrole.speech.engines.registry import EngineRegistry
from eqrole.speech.engines.base import CuedSegment
from eqrole.speech.levels import LOW_DB, WHISPER_DB, group_level, segment_level, tag_level, word_level
from eqrole.speech.postprocess import (TARGET_LUFS, level_gains, loudness, peak_limit, resample_hq, time_stretch,
                                       trim_silence)
from eqrole.speech.supervisor import Supervisor

SAY = "准备了这么久，却没有得到想要的结果，确实会很难受。你愿意和我说说，最让你在意的是哪一部分吗？"


def seg(text, **kw):
    return SpeechSegment(text=text, **kw)


@pytest.mark.parametrize("engine,model,voice,path", [
    ("qwen_cloud", "qwen3-tts-flash", "Cherry", "/services/aigc/multimodal-generation/generation"),
    ("qwen_cloud_plus", "qwen-audio-3.1-tts-plus", "longanlingxin_v3.1", "/services/audio/tts/SpeechSynthesizer"),
])
def test_cloud_speech_protocol(pipeline, engine, model, voice, path):
    adapter = pipeline.tts.adapter(engine)
    adapter.settings.dashscope_api_key = "test"
    adapter.settings.qwen_audio_tts_base_url = "https://workspace.example/api/v1"
    wav = pcm16_to_wav(bytes(480), 24000)

    def handle(req):
        if req.method == "GET":
            assert "Authorization" not in req.headers
            return httpx.Response(200, content=wav)
        assert req.url.path.endswith(path)
        body = json.loads(req.content)
        assert body["model"] == model
        inp = body["input"]
        assert inp["text"] == "你好。" and inp["voice"] == voice
        if engine == "qwen_cloud_plus":
            assert req.url.host == "workspace.example"
            assert inp["instruction"] and inp["format"] == "wav" and inp["sample_rate"] == 24000
            assert inp["rate"] == 1.0  # 原生变速
        else:  # qwen3-tts-flash 没有风格控制，只按文字设置语种
            assert set(inp) == {"text", "voice", "language_type"} and inp["language_type"] == "Chinese"
        return httpx.Response(200, json={"output": {"audio": {"url": "https://media.example/speech.wav"}}})

    binding = TTSBinding(engine=engine, voice_id=voice, base_style="温柔")
    with httpx.Client(transport=httpx.MockTransport(handle)) as adapter.http:
        ref = pipeline.tts.registry.resolve_voice(engine, voice)
        audio = adapter.synthesize_segment(seg("你好。"), ref, binding)
        assert audio.sr == 24000



def test_plus_enrolls_library_voice_once_and_refreshes_changed_recording(pipeline):
    from eqrole.speech.engines.qwen_enrollment import enrolled_voice

    engine = "qwen_cloud_plus"
    registry = pipeline.tts.registry
    assert "qwen_cloud_audio_flash" not in registry.engines
    assert {v["kind"] for v in registry.voice_options(engine)} == {"preset", "library"}
    assert {v["kind"] for v in registry.voice_options("qwen_cloud")} == {"preset"}
    adapter = pipeline.tts.adapter(engine)
    ref = registry.resolve_voice(engine, "xiaozhou_f")
    actions = []
    voice_ids = []

    def handle(req):
        body = json.loads(req.content)
        assert body["model"] == "voice-enrollment"
        inp = body["input"]
        actions.append(inp["action"])
        if inp["action"] == "list_voice":
            return httpx.Response(200, json={"output": {"voice_list": []}})
        if inp["action"] == "create_voice":
            assert inp["audio"].startswith("data:audio/wav;base64,")
            voice_ids.append(f"{inp['target_model']}-{inp['prefix']}-id")
            return httpx.Response(200, json={"output": {"voice_id": voice_ids[-1]}})
        assert inp == {"action": "query_voice", "voice_id": voice_ids[-1]}
        return httpx.Response(200, json={"output": {"status": status, "target_model": adapter.model}})

    with httpx.Client(transport=httpx.MockTransport(handle)) as http:
        args = (ref, adapter.model, "https://workspace.example/api/v1", "test", http, adapter.settings.runtime_path)
        status = "UNDEPLOYED"
        with pytest.raises(TTSError, match="UNDEPLOYED"):
            enrolled_voice(*args)
        status = "OK"
        first = enrolled_voice(*args)
        assert actions == ["list_voice", "create_voice", "query_voice", "query_voice"]
        actions.clear()
        assert enrolled_voice(*args) == first and not actions
        ref.ref_audio.write_bytes(pcm16_to_wav(bytes(2400), 24000))
        assert enrolled_voice(*args) != first
        assert actions == ["list_voice", "create_voice", "query_voice"]


@pytest.mark.parametrize("old_voice,plus_voice", [("xunanchuan_v3.1", "xunanchuan_v3.1"),
                                                   ("longcheng_v3.1", "longanlingxin_v3.1")])
def test_saved_flash_instances_use_plus(store, catalog, old_voice, plus_voice):
    from eqrole.schemas import Instance
    card = catalog.role("study_buddy")
    old = TTSBinding(engine="qwen_cloud_audio_flash", voice_id=old_voice, base_speed=1.12)
    store.create_instance(Instance(id="old-flash", card_id=card.id, card=card, label="历史实例", tts=old, canary="test"))
    binding = store.get_instance("old-flash").tts
    assert (binding.engine, binding.voice_id, binding.base_speed) == ("qwen_cloud_plus", plus_voice, 1.12)


# ---------------------------------------------------------------- 导演：规则 / plain / 校验
def test_split_sentences_is_lossless():
    for text in ["……嗯，好吧。那今晚先看错题？好！", SAY, "没有标点的一句话", "一。二。三。四。五。六。"]:
        parts = split_sentences(text)
        assert "".join(parts).replace(" ", "") == text.replace(" ", "") and 1 <= len(parts) <= 4


def test_rule_and_plain_directors():
    plan = StrategyPlan(primary="comfort", voice_style=VoiceStyle(speech_rate=-15, instruction="温柔、语速稍慢"))
    b = TTSBinding(engine="fake", voice_id="tone_a", base_style="亲切自然")
    s = rule_script(SAY, plan=plan, perception=None, binding=b, card_id="study_buddy")
    assert [g.emotion for g in s.segments] == ["concerned"]
    assert s.segments[0].speed == 0.85 and s.segments[0].pause_after_ms == 0
    assert s.segments[0].text == SAY and s.response_strategy == ["comfort"]
    p = plain_script(SAY, plan=plan, perception=None, binding=b, card_id="study_buddy")
    assert len(p.segments) == 1 and p.segments[0].style == "亲切自然" and p.director == "plain"


def test_validate_rejects_changed_text_and_clamps():
    with pytest.raises(ScriptInvalid):
        validate_script(SpeechScript(segments=[seg("完全不同")]), SAY)
    script = SpeechScript(segments=[
        seg("准备了这么久，却没有得到想要的结果，", emotion="sad", emotion_intensity=0.95, speed=1.5,
            pause_after_ms=900, nonverbal="sigh", style="带着哭腔，温柔", emphasis=["这么久", "不存在的词"]),
        seg("确实会很难受。", pause_after_ms=900, nonverbal="light_laugh"),
        seg("你愿意和我说说，最让你在意的是哪一部分吗？", pause_after_ms=500)])
    out = validate_script(script, SAY)
    a, b, c = out.segments
    assert a.emotion_intensity == 0.6 and a.speed == 1.15 and "哭腔" not in a.style and a.emphasis == ["这么久"]
    assert a.nonverbal == "sigh" and b.nonverbal is None  # 每条最多 1 个
    assert c.pause_after_ms == 0 and a.pause_after_ms + b.pause_after_ms <= 1500
    assert any("不夸张" in n for n in out.notes)


def test_validate_safety_caps():
    script = SpeechScript(segments=[seg(SAY, emotion_intensity=0.5, speed=1.1, nonverbal="breath")])
    out = validate_script(script, SAY, strategy="safety")
    s = out.segments[0]
    assert s.emotion_intensity == 0.3 and s.speed == 1.0 and s.nonverbal is None


def test_llm_director_falls_back_on_invalid_output(pipeline, fakes):
    fakes["llm"].director_hook = lambda listing: {"groups": []}
    inst = pipeline.create_instance("study_buddy")
    turn = pipeline.run_turn(inst.id, text="考砸了")
    script = pipeline.store.get_variant(turn.variants[0].id).speech_script
    assert script.director == "rules" and any("改用规则导演" in n for n in script.notes)


def test_llm_director_falls_back_on_llm_error(pipeline, fakes):
    def boom(say):
        raise RuntimeError("网络错误")

    fakes["llm"].director_hook = boom
    inst = pipeline.create_instance("study_buddy")
    turn = pipeline.run_turn(inst.id, text="考砸了")
    script = pipeline.store.get_variant(turn.variants[0].id).speech_script
    assert script.director == "rules" and any("调用失败" in n for n in script.notes)


def test_director_sees_previous_style_and_boundary(pipeline, fakes):
    inst = pipeline.create_instance("study_buddy")
    pipeline.run_turn(inst.id, text="第一句")
    pipeline.run_turn(inst.id, text="第二句")
    user = fakes["llm"].last("director")[-1]["content"]
    assert "上一轮是这样说的" in user and "<<<data-" in user


# ---------------------------------------------------------------- 适配器（请求映射）
def _render(pipeline, engine, voice, script=None, **binding_kw):
    b = TTSBinding(engine=engine, voice_id=voice, **binding_kw)
    script = script or SpeechScript(segments=[
        seg("准备了这么久，确实会很难受。", style="温柔、关切", emotion="concerned", emotion_intensity=0.35,
            speed=0.9, pause_after_ms=400, nonverbal="sigh", emphasis=["很难受"]),
        seg("你愿意和我说说吗？", emotion="warm", emotion_intensity=0.25)])
    return pipeline.tts.render(script, b)


def test_qwen3_custom_and_clone(pipeline, fakes):
    wav, info = _render(pipeline, "qwen3_tts_custom", "Serena")
    p = fakes["workers"].worker_payloads()[0]
    assert p["mode"] == "custom" and p["speaker"] == "Serena" and "语气关切" in p["instruct"]
    assert "非语言声音（sigh）" in info.dropped and "强调词" in info.dropped
    _, info = _render(pipeline, "qwen3_tts_clone", "xiaozhou_f")
    p = fakes["workers"].worker_payloads()[-1]
    assert p["mode"] == "clone" and p["ref_audio"].endswith("xiaozhou_f.wav") and "instruct" not in p
    assert "风格与情绪" in info.dropped


def test_indextts_vector_and_native_speed(pipeline, fakes):
    wav, info = _render(pipeline, "indextts25", "xiaozhou_f", base_speed=1.0)
    p = fakes["workers"].worker_payloads()[0]
    assert p["duration_factor"] == pytest.approx(1 / 0.9, abs=0.01) and p["lang"] == "ZH"
    assert len(p["emo_vector"]) == 8 and p["emo_vector"][5] > 0  # melancholic
    assert info.segments[0].native_speed is True


def test_voxcpm_style_prefix(pipeline, fakes):
    _render(pipeline, "voxcpm2", "xiaozhou_f")
    p = fakes["workers"].worker_payloads()[0]
    assert p["text"].startswith("(温柔、关切") and p["reference_wav_path"] and p["cfg_value"] == 2.0
    assert "prompt_text" not in p


def test_fish_backends(pipeline, fakes):
    _, info = _render(pipeline, "fish_s2", "xiaozhou_f")
    kind, url, body = fakes["workers"].requests[0]
    assert kind == "s2cpp" and url.endswith("/generate")
    text = body.decode("utf-8", "ignore")
    assert "[soft caring tone] [sigh]" in text and "[emphasis]很难受" in text and "参考文本" in text
    assert info.sample_rate == 24000 and not info.dropped
    pipeline.tts.adapter("fish_s2").options["backend"] = "audiocpp"
    _render(pipeline, "fish_s2", "xiaozhou_f")
    kind, url, body = fakes["workers"].requests[-1]
    assert kind == "audiocpp" and body["voice"] == "xiaozhou_f" and body["model"] == "fish"


def test_fish_text_and_emo_vector_tables():
    assert fish_text(seg("好的。", emotion="neutral")) == "好的。"
    assert fish_text(seg("哈哈好。", emotion="playful", emotion_intensity=0.5, nonverbal="light_laugh")) \
        == "[light playful tone] [chuckle] 哈哈好。"
    v = emo_vector("happy", 0.6)
    assert len(v) == 8 and max(v) <= 0.9 and abs(sum(v) - 1) < 0.2


def test_render_applies_speed_pause_and_resample(pipeline):
    script = SpeechScript(segments=[seg("一二三四五六七八九十", speed=1.0, pause_after_ms=500),
                                    seg("一二三四五六七八九十", speed=0.85)])
    wav, info = pipeline.tts.render(script, TTSBinding(engine="fake", voice_id="tone_a"))
    x, sr = read_wav(wav)
    a, b = info.segments
    assert sr == 24000 and b.duration_s == pytest.approx(a.duration_s / 0.85, rel=0.05)
    assert info.duration_s == pytest.approx(a.duration_s + 0.5 + b.duration_s, abs=0.02)


def test_automatic_director_preserves_words_and_manual_controls():
    parts = SpeechScript(segments=[seg("We can.", pause_after_ms=150), seg("Take our time.")])
    say = "We can. Take our time."
    auto = validate_script(parts, say, automatic=True)
    assert [s.text for s in auto.segments] == [say]
    manual = validate_script(parts, say)
    assert "".join(s.text for s in manual.segments) == say
    assert manual.segments[0].pause_after_ms == 150
    parts.segments[0].text = "We can"
    parts.segments[1].emotion = "serious"
    with pytest.raises(ScriptInvalid, match="词句中间"):
        validate_script(parts, "We can Take our time.", automatic=True)


@pytest.mark.parametrize("engine", ["qwen3_tts_custom", "qwen3_tts_clone", "indextts25", "voxcpm2", "qwen_cloud", "fish_s2"])
def test_adapter_groups_follow_controls(pipeline, engine):
    adapter = pipeline.tts.adapter(engine)
    binding = TTSBinding(engine=engine, voice_id="sample")
    first, second = seg("我在呢。", emotion="warm"), seg("你慢慢说。", emotion="warm")
    def count(manual=False):
        return len(list(adapter.groups([first, second], binding, manual=manual)))
    assert count() == 1
    second.emotion = "encouraging"
    assert count() == (1 if engine == "fish_s2" else 2)
    first.emotion, second.emotion = "sad", "happy"
    assert count() == 2
    first.emotion = second.emotion
    first.pause_after_ms = 160
    assert count(manual=True) == 2
    first.pause_after_ms = 650
    assert count() == 2
    first.pause_after_ms, second.speed = 0, 1.12
    assert count() == 2


@pytest.mark.parametrize("backend", ["s2cpp", "audiocpp"])
def test_fish_marks_transitions_inside_one_request(pipeline, fakes, backend):
    pipeline.tts.adapter("fish_s2").options["backend"] = backend
    script = SpeechScript(segments=[seg("先坐一会儿。", emotion="calm", style="轻声"),
                                    seg("我陪你慢慢聊。", emotion="warm", emphasis=["慢慢"], speed=1.04)])
    _, info = _render(pipeline, "fish_s2", "xiaozhou_f", script)
    assert len(fakes["workers"].requests) == len(info.segments) == 1
    actual = info.segments[0]
    assert actual.text == "先坐一会儿。我陪你慢慢聊。"
    assert (actual.request.get("text") or actual.request["input"]) == (
        "[calm tone] [low volume] 先坐一会儿。[warm gentle tone] [slightly faster] 我陪你[emphasis]慢慢聊。")


def test_worker_errors_are_reported(pipeline, fakes):
    fakes["workers"].fail_with = 500
    with pytest.raises(TTSError, match="HTTP 500"):
        _render(pipeline, "voxcpm2", "xiaozhou_f")
    fakes["workers"].fail_with = None
    fakes["workers"].healthy = False
    pipeline.tts.registry.workers["voxcpm"].cmd = None  # 外部服务：不健康时直接报错，不回退
    with pytest.raises(TTSError, match="没有运行"):
        _render(pipeline, "voxcpm2", "xiaozhou_f")


# ---------------------------------------------------------------- 后处理
def test_time_stretch_and_helpers():
    sr = 24000
    t = np.arange(sr * 3) / sr
    x = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    for rate in (0.85, 1.15):
        y = time_stretch(x, sr, rate)
        assert len(y) == pytest.approx(len(x) / rate, rel=0.03)
        spec = np.abs(np.fft.rfft(y[:sr] * np.hanning(sr)))
        assert abs(int(np.argmax(spec)) - 220) <= 2  # 变速不变调
    assert len(resample_hq(x, 24000, 22050)) == pytest.approx(len(x) * 22050 / 24000, abs=2)
    padded = np.concatenate([np.zeros(sr), x, np.zeros(sr)])
    assert len(trim_silence(padded, sr)) < len(x) + sr * 0.1


# ---------------------------------------------------------------- 响度
def _speechy(sr, seconds, amp=0.2, seed=0):
    """带音节起伏的噪声，近似语音的响度特性。"""
    rng = np.random.default_rng(seed)
    t = np.arange(int(sr * seconds)) / sr
    env = np.clip(np.sin(2 * np.pi * 3 * t), 0, None) ** 0.5
    return (amp * rng.standard_normal(len(t)) * env).astype(np.float32)


@pytest.mark.parametrize("sr", [24000, 48000])
def test_loudness_matches_bs1770(sr):
    t = np.arange(sr * 3) / sr
    # BS.1770 的校准点：997 Hz、峰值 0.1 的正弦 = -23.0 LUFS
    assert loudness((0.1 * np.sin(2 * np.pi * 997 * t)).astype(np.float32), sr) == pytest.approx(-23.0, abs=0.1)
    x = _speechy(sr, 2.0)
    gap = np.zeros(sr, np.float32)
    # 门限去掉停顿：中间留一秒空白，响度基本不变（RMS 会低约 1.8 dB）
    assert loudness(np.concatenate([x[:sr], gap, x[sr:]]), sr) == pytest.approx(loudness(x, sr), abs=0.3)
    assert loudness(np.zeros(sr, np.float32), sr) == -70.0


def test_peak_limit_only_touches_peaks():
    sr = 24000
    x = _speechy(sr, 3.0, 0.1)
    spikes = [int(sr * 0.7), int(sr * 2.1)]
    for i in spikes:
        x[i:i + 24] = 1.2  # 1 ms 的超限瞬时峰
    y = peak_limit(x, sr)
    assert np.abs(y).max() <= 10 ** (-1 / 20) + 1e-6
    far = np.ones(len(x), bool)
    for i in spikes:
        far[i - int(sr * 0.03):i + int(sr * 0.03)] = False
    assert np.array_equal(y[far], x[far])  # 峰值 30 ms 以外原样不动，不整体缩小
    quiet = _speechy(sr, 1.0, 0.05)
    assert peak_limit(quiet, sr) is quiet


@pytest.mark.parametrize("length", [1, 48])
def test_peak_limit_preserves_short_clip_length(length):
    samples = np.full(length, 1.1, dtype=np.float32)
    limited = peak_limit(samples, 24000)
    assert limited.shape == samples.shape
    assert np.max(np.abs(limited)) <= 10 ** (-1 / 20) + 1e-6


def test_level_gains_only_separate_quiet_groups():
    sr = 24000
    a, b = _speechy(sr, 2.0, 0.2, 1), _speechy(sr, 1.5, 0.05, 2)  # b 比 a 轻约 12 dB
    out = lambda xs, gs: [loudness(x, sr) + g for x, g in zip(xs, gs)]  # noqa: E731
    # 全是正常的组：同一个增益，整条归一到目标，组间起伏保留
    g = level_gains([a, b], [0, 0], sr)
    assert g[0] == pytest.approx(g[1])
    assert loudness(np.concatenate([a * 10 ** (g[0] / 20), b * 10 ** (g[1] / 20)]), sr) == pytest.approx(TARGET_LUFS, abs=0.2)
    # 引擎没有放轻耳语：单独压到比正常轻 6 dB
    la, lb = out([a, a], level_gains([a, a], [0, WHISPER_DB], sr))
    assert la == pytest.approx(TARGET_LUFS, abs=0.1) and lb == pytest.approx(TARGET_LUFS + WHISPER_DB, abs=0.1)
    # 引擎已经轻到合适的范围：不再调整（与正常组同一增益）
    quieter = a * 10 ** (-7 / 20)
    g = level_gains([a, quieter], [0, WHISPER_DB], sr)
    assert g[0] == pytest.approx(g[1])
    # 轻过头（-12 dB）：拉回到目标下限（-9 dB），保证听得清
    _, lb = out([a, b], level_gains([a, b], [0, WHISPER_DB], sr))
    assert lb == pytest.approx(TARGET_LUFS + WHISPER_DB - 3, abs=0.2)
    # 整条消息都压低声音：整条归一到放轻后的目标
    (lb,) = out([b], level_gains([b], [LOW_DB], sr))
    assert lb == pytest.approx(TARGET_LUFS + LOW_DB, abs=0.1)


def test_quiet_levels_need_explicit_cues():
    assert word_level("耳语，凑近了说") == WHISPER_DB
    assert word_level("压低声音，像在说秘密") == LOW_DB
    assert word_level("轻声、关切，语速放慢") == 0  # 常见的柔和语气照常处理
    assert word_level("温柔，不要耳语") == 0 and word_level("Don't whisper.") == 0
    assert tag_level("[whispering] 其实我也偷偷吃过一次。") == WHISPER_DB
    assert tag_level("[soft tone] 其实我也偷偷吃过一次。") == 0
    assert tag_level("[low voice] [chuckling] 其实我也偷偷吃过。[emphasis]别告诉别人。") == LOW_DB  # 声音、强调不打断
    assert tag_level("[whispering] 嗯。[happy] 不过说回来，明天我们一起去吧！") == 0  # 只覆盖了一小部分
    assert segment_level(seg("其实我也偷偷吃过。", style="压低声音")) == LOW_DB
    cued = CuedSegment(text="其实我也偷偷吃过。", cue=SegmentCue(source_text="其实我也偷偷吃过。",
                                                                 tagged_text="[whispers]其实我也偷偷吃过。"))
    assert segment_level(cued) == WHISPER_DB
    # 角色本来就是耳语风格：耳语是常态，不再额外放轻
    assert segment_level(seg("晚安。", style="耳语"), base_style="耳语般轻柔") == 0
    assert group_level([seg("好呀好呀，那就这么说定了。"), seg("嘘。", style="耳语")]) == 0  # 放轻的只占一小部分
    assert group_level([seg("嘘。"), seg("其实我也偷偷吃过好几次呢。", style="耳语")]) == WHISPER_DB


def test_render_keeps_messages_equally_loud_unless_whispered(pipeline):
    b = TTSBinding(engine="fake", voice_id="tone_a")
    script = SpeechScript(segments=[seg("先说一句正常的话。", part=0), seg("再说一句正常的话。", part=1),
                                    seg("这一句要小声说。", part=2, style="耳语，凑近了说")])
    levels, infos = [], []
    for i in range(3):
        wav, info = pipeline.tts.render(script, b, part=i)
        x, sr = read_wav(wav)
        levels.append(loudness(x, sr))
        infos.append(info)
    assert levels[0] == pytest.approx(TARGET_LUFS, abs=0.2) and levels[1] == pytest.approx(levels[0], abs=0.2)
    assert levels[2] == pytest.approx(TARGET_LUFS + WHISPER_DB, abs=0.2)
    assert infos[2].segments[0].level_db == pytest.approx(WHISPER_DB, abs=0.2)
    assert any("耳语" in n for n in infos[2].notes) and not any("耳语" in n for n in infos[0].notes)
    # 整份合成（导出）：正常的消息在目标响度，耳语那条仍然轻 6 dB
    wav, info = pipeline.tts.render(script, b)
    assert [s.level_db for s in info.segments] == [0, 0, pytest.approx(WHISPER_DB, abs=0.2)]


# ---------------------------------------------------------------- 引擎清单与启停（真实子进程）
def test_default_registry_is_consistent(settings):
    reg = EngineRegistry(PROJECT_ROOT / "data" / "tts_engines.yaml", settings.voice_library_file)
    assert {"qwen3_tts_custom", "qwen3_tts_clone", "indextts25", "voxcpm2", "fish_s2", "qwen_cloud"} <= set(reg.engines)
    assert reg.engines["qwen3_tts_custom"].worker == reg.engines["qwen3_tts_clone"].worker == "qwen3"
    for e in reg.engines.values():
        if e.user_voice:
            assert any(v["id"] == e.user_voice for v in reg.voice_options(e.id)) or e.library


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_supervisor_starts_and_evicts_real_workers(settings, tmp_path):
    import httpx

    ports = [_free_port(), _free_port()]
    cfg = {"workers": {f"w{i}": {"url": f"http://127.0.0.1:{p}", "vram_gb": 4, "launch": {
        "cmd": [sys.executable, str(PROJECT_ROOT / "tts_workers" / "fake_worker.py"), "--port", str(p),
                "--load-delay", "0.3"], "startup_timeout_s": 30}} for i, p in enumerate(ports)},
           "engines": {f"e{i}": {"adapter": "generic", "worker": f"w{i}", "voices": {"presets": ["tone_a"]}}
                       for i in range(2)}}
    path = tmp_path / "engines.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    reg = EngineRegistry(path, settings.voice_library_file)
    sup = Supervisor(reg, settings.model_copy(update={"tts_max_resident": 1}), httpx.Client())
    try:
        assert sup.status("w0") == "stopped"
        sup.ensure("w0")
        assert sup.status("w0") == "running"
        sup.ensure("w1")  # 常驻上限 1：先停 w0
        assert sup.status("w1") == "running" and sup.status("w0") == "stopped"
        r = httpx.post(f"http://127.0.0.1:{ports[1]}/synthesize", json={"text": "你好"})
        assert r.status_code == 200 and r.headers["x-sample-rate"] == "22050"
        assert json.loads(httpx.get(f"http://127.0.0.1:{ports[1]}/health").text)["ready"] is True
    finally:
        sup.stop_all()
    assert sup.status("w1") == "stopped"


def test_supervisor_reports_missing_binary(settings, tmp_path):
    import httpx

    cfg = {"workers": {"w": {"url": f"http://127.0.0.1:{_free_port()}", "vram_gb": 4,
                             "launch": {"cmd": ["/nonexistent/bin/s2", "--server"]}}},
           "engines": {"e": {"adapter": "fish", "worker": "w", "voices": {"library": True}}}}
    path = tmp_path / "engines.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    sup = Supervisor(EngineRegistry(path, settings.voice_library_file), settings, httpx.Client())
    with pytest.raises(TTSError, match="启动程序不存在"):
        sup.ensure("w")
