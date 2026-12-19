"""多条回复、按句分组的配音导演、配音输入转换，以及通用严格结构化输出。不发真实请求。"""

import json
from typing import Optional

import pytest
from pydantic import BaseModel

from eqrole.agent.generator import EditedReply, ReplyOut, moderate_parts, reply_with_guard, truncate_parts
from eqrole.director.llm import DirectorGroup, assemble, number_sentences
from eqrole.director.validate import ScriptInvalid, validate_script
from eqrole.llm.client import SchemaUnsupported, _NO_SCHEMA, chat_model, drop_null_defaults, strict_schema
from eqrole.schemas import (EngineCues, InputVerdict, Instance, OutputIssue, ReplyPart, SegmentCue, SpeechScript,
                            SpeechSegment, TTSBinding, Turn, Variant)
from eqrole.speech.engines.base import CuedSegment
from eqrole.speech.prep.profiles import TagBudget, clean_instruction, clean_tagged, clean_weights, normalize_emo
from eqrole.store import new_id

# 总长 50 字以上：适度分条时保留两条
TWO = [("听起来你今天真的挺累的，复习了一整天，脑子估计已经转不动了。先别急着收拾。", "comfort"),
       ("晚上早点睡，明天上午精神好的时候再整理错题，效率会高很多吧？", "advise")]


# ---------------------------------------------------------------- 严格结构化输出
class Inner(BaseModel):
    name: str
    tags: list[str] = []


class Outer(BaseModel):
    title: str  # 字段名恰好是 schema 关键字
    inner: Inner
    note: Optional[str] = None
    count: int = 3


def test_strict_schema_closes_objects_and_makes_defaults_nullable():
    s = strict_schema(Outer)
    assert s["additionalProperties"] is False and set(s["required"]) == {"title", "inner", "note", "count"}
    assert "title" in s["properties"] and {"type": "null"} in s["properties"]["count"]["anyOf"]
    inner = s["$defs"]["Inner"]
    assert inner["additionalProperties"] is False and set(inner["required"]) == {"name", "tags"}
    data = drop_null_defaults({"title": "t", "inner": {"name": "n", "tags": None}, "note": None, "count": None},
                              Outer.model_json_schema())
    out = Outer.model_validate(data)
    assert out.count == 3 and out.inner.tags == [] and out.note is None


class _SchemaLLM:
    def __init__(self, accept: bool):
        self.accept, self.formats = accept, []

    def chat_json(self, messages, *, model=None, temperature=0.3, response_format=None):
        self.formats.append((response_format or {}).get("type", "json_object"))
        if response_format and not self.accept:
            raise SchemaUnsupported("400")
        return {"title": "t", "inner": {"name": "n", "tags": None}, "note": None, "count": None}


def test_strict_output_for_any_model_and_fallback_is_cached():
    ok = _SchemaLLM(accept=True)
    assert chat_model(ok, [], Outer, model="qwen3.8-flash", strict_output=True).count == 3
    assert ok.formats == ["json_schema"]
    _NO_SCHEMA.discard("old-model")
    old = _SchemaLLM(accept=False)
    chat_model(old, [], Outer, model="old-model", strict_output=True)
    chat_model(old, [], Outer, model="old-model", strict_output=True)
    assert old.formats == ["json_schema", "json_object", "json_object"] and "old-model" in _NO_SCHEMA
    _NO_SCHEMA.discard("old-model")


# ---------------------------------------------------------------- 回复结构与防护
def test_reply_out_accepts_messages_and_legacy_say():
    r = ReplyOut.model_validate({"messages": [{"say": "嗯。", "purpose": "listen"}, {"say": "  "},
                                              {"say": "你呢？", "purpose": "不存在"}], "note": "null"})
    assert [m.say for m in r.messages] == ["嗯。", "你呢？"] and r.messages[1].purpose is None and r.note is None
    assert r.say == "嗯。\n你呢？" and ReplyOut(say="好").messages[0].say == "好"
    with pytest.raises(ValueError):
        ReplyOut(say=" ")
    assert EditedReply.model_validate({"spoken_text": "x"}).spoken_parts == ["x"]


def _guard(drafts, catalog, scope="respond", **kw):
    queue = list(drafts)

    def produce(feedback, scope_now):
        d = queue.pop(0) if len(queue) > 1 else queue[0]
        return ReplyOut(messages=[ReplyPart(say=t, purpose=p) for t, p in d])

    return reply_with_guard(produce, role=catalog.role("study_buddy"), canary="ZQ-x", max_chars=100,
                            verdict=InputVerdict(), seed="s", task_scope=scope, **kw)


def test_guard_keeps_messages_and_merges_declines(catalog):
    gen = _guard([TWO], catalog)
    assert [p.purpose for p in gen.parts] == ["comfort", "advise"] and gen.say == "\n".join(t for t, _ in TWO)
    seen = []
    gen = _guard([TWO], catalog, scope="decline", scope_checker=lambda say, note, scope: seen.append(say) or [])
    assert len(gen.parts) == 1 and "\n" not in seen[0]
    assert any("合成一条" in i.detail for i in gen.guard.output_issues)


def test_guard_counts_total_length_and_truncates_by_message(catalog):
    long = [("这是第一条比较长的消息，" * 5, "comfort"), ("这是第二条也挺长的消息，" * 5, "advise")]
    gen = _guard([long], catalog)
    assert gen.guard.action == "rewritten" and sum(len(p.say) for p in gen.parts) <= 100
    assert any(i.kind == "too_long" for i in gen.guard.output_issues)
    # 后面那条一句都放不下就整条丢弃，放得下的整句保留；不截半句
    parts = truncate_parts([ReplyPart(say="一" * 60 + "。"), ReplyPart(say="二" * 60 + "。")], 100)
    assert [len(p.say) for p in parts] == [61]
    parts = truncate_parts([ReplyPart(say="一" * 60 + "。"), ReplyPart(say="二" * 20 + "。" + "三" * 30 + "。")], 100)
    assert [p.say[-2:] for p in parts] == ["一。", "二。"]
    # 英文按单词计长度，不会被截成半个单词
    en = [ReplyPart(say="Honestly, focus is a skill, not willpower. What works for me is the pomodoro method."),
          ReplyPart(say="Twenty five minutes of work, then a short break. Repeat it four times.")]
    assert truncate_parts(en, 60)[1].say == "Twenty five minutes of work, then a short break."


def test_short_replies_are_not_split():
    short = [ReplyPart(say="你好呀，我是金子文。", purpose="listen"), ReplyPart(say="最近怎么样？", purpose="clarify")]
    assert [(p.say, p.purpose) for p in moderate_parts(short)] == [("你好呀，我是金子文。最近怎么样？", "listen")]
    # 不到 110 字最多两条：合并总长最短的相邻两条，目的取较长那条的
    three = [ReplyPart(say="操作系统、数据库、概率论，四门硬课的作业加项目再加汇报全堆一块儿了。", purpose="listen"),
             ReplyPart(say="换谁都会觉得头大。", purpose="comfort"),
             ReplyPart(say="你想先吐槽缓一缓，还是挑个最急的看看怎么拆？", purpose="clarify")]
    merged = moderate_parts(three)
    assert [p.purpose for p in merged] == ["listen", "clarify"]
    assert merged[1].say == "换谁都会觉得头大。你想先吐槽缓一缓，还是挑个最急的看看怎么拆？"
    long = [ReplyPart(say="一" * 40 + "。"), ReplyPart(say="二" * 40 + "。"), ReplyPart(say="三" * 40 + "。")]
    assert len(moderate_parts(long)) == 3
    # 英文接在句号后面补空格，没有句末标点时先补上
    en = moderate_parts([ReplyPart(say="Sounds rough"), ReplyPart(say="Get some sleep.")])
    assert en[0].say == "Sounds rough. Get some sleep."


def test_reply_that_treats_speech_as_typing_is_edited(catalog):
    seen = []

    def polish(original, repair):
        seen.append(repair)
        return ReplyOut(messages=[ReplyPart(say="PV 操作看书能懂、做题卡住很常见，关键是先找准信号量的初值。")])

    remark = [("你是不是打错字了？看书能动是什么意思，是想说能懂吗？PV 操作做题卡住很常见。", "clarify")]
    gen = _guard([remark], catalog, polish=polish, user_text="PV操作我看书能动，但是一做真题就无从下手")
    assert seen and "语音识别" in seen[0] and "打错字" not in gen.say
    # 对方自己说到错别字时，回复谈错别字是正常的
    seen.clear()
    gen = _guard([[("错别字多半是赶时间，交之前通读一遍就能挑出大半。", "advise")]], catalog, polish=polish,
                 user_text="我论文里错别字好多")
    assert not seen and not any(i.kind == "written_input" for i in gen.guard.output_issues)


def test_style_edit_can_drop_a_message(catalog):
    def polish(original, repair):
        return ReplyOut(messages=original.messages[:1])

    gen = _guard([TWO], catalog, polish=polish,
                 scope_checker=lambda say, note, scope: [] if len(say.split("\n")) == 1 else
                 [OutputIssue(kind="repeated_phrase", detail="删去重复", severity="notice")])
    assert len(gen.parts) == 1 and gen.guard.attempts == 2


# ---------------------------------------------------------------- 导演：按句分组
def test_assemble_respects_sentences_and_messages():
    parts = [ReplyPart(say=t, purpose=p) for t, p in TWO]
    numbered = number_sentences(parts)
    assert [p for p, _ in numbered] == [0, 0, 1]
    # 一组跨了两条消息、漏了第 2 句：在消息边界拆开，漏掉的句子跟前一组
    groups = [DirectorGroup(sentences=[0], emotion="concerned", nonverbal="sigh"),
              DirectorGroup(sentences=[2], emotion="encouraging")]
    segs, notes = assemble(groups, numbered)
    assert [(s.part, s.emotion) for s in segs] == [(0, "concerned"), (1, "encouraging")]
    assert segs[0].text == TWO[0][0] and segs[0].nonverbal == "sigh" and notes
    cross = assemble([DirectorGroup(sentences=[0, 1, 2], emotion="warm", nonverbal="sigh")], numbered)[0]
    assert [s.part for s in cross] == [0, 1] and cross[1].nonverbal is None
    many = assemble([DirectorGroup(sentences=[i], emotion=e) for i, e in
                     enumerate(["warm", "sad", "happy"])], number_sentences([ReplyPart(say="一。二。三。")]))[0]
    assert len(many) == 2 and many[1].text == "二。三。"  # 每条消息最多两组


def test_validate_checks_each_message():
    parts = [ReplyPart(say=t) for t, _ in TWO]
    ok = SpeechScript(segments=[SpeechSegment(text=TWO[0][0], part=0, pause_after_ms=600, nonverbal="sigh"),
                                SpeechSegment(text=TWO[1][0], part=1, nonverbal="light_laugh")])
    out = validate_script(ok, parts)
    assert out.segments[0].pause_after_ms == 0 and out.segments[1].nonverbal == "light_laugh"  # 每条各 1 个
    swapped = SpeechScript(segments=[SpeechSegment(text=TWO[0][0], part=1), SpeechSegment(text=TWO[1][0], part=0)])
    with pytest.raises(ScriptInvalid):
        validate_script(swapped, parts)
    moved = SpeechScript(segments=[SpeechSegment(text=TWO[0][0] + TWO[1][0], part=0),
                                   SpeechSegment(text="", part=1)])
    with pytest.raises(ScriptInvalid):
        validate_script(moved, parts)


# ---------------------------------------------------------------- 配音输入转换：校验
def test_fish_tags_validation():
    seg = SpeechSegment(text="哈哈，那也太巧了吧！你后来怎么办的？", emotion="playful", part=0)
    budget = TagBudget()
    text, notes = clean_tagged("fish_tags", seg, "[slightly excited] [chuckling] 哈哈，那也太巧了吧！[curious] 你后来怎么办的？",
                               strategy="listen", budget=budget)
    assert text and "[chuckling]" in text and not notes
    assert clean_tagged("fish_tags", seg, "[chuckling] 哈哈，那太巧了吧！", strategy="", budget=TagBudget())[0] is None
    text, notes = clean_tagged("fish_tags", seg, "[screaming] " + seg.text, strategy="", budget=TagBudget())
    assert "[screaming]" not in text and "词表外" in notes[0]  # 词表外的标签只去掉它自己
    sad = SpeechSegment(text="唉，真难受。", emotion="sad", part=1)
    text, notes = clean_tagged("fish_tags", sad, "[laughing] 唉，真难受。", strategy="comfort", budget=TagBudget())
    assert "[laughing]" not in text and "唉，真难受。" in text and "不合时宜" in notes[0]
    second = SpeechSegment(text="好。", part=0)
    text, notes = clean_tagged("fish_tags", second, "[sigh] 好。", strategy="", budget=budget)  # 同一条消息第二个
    assert "[sigh]" not in text and "额度" in notes[0]


def test_qwen_audio_and_vector_and_instruction_validation():
    seg = SpeechSegment(text="我在呢。", part=0)
    assert clean_tagged("qwen_audio", seg, "[empathetic]我在呢。", strategy="", budget=TagBudget())[0] == "[empathetic]我在呢。"
    assert clean_tagged("qwen_audio", seg, "[soft tone]我在呢。", strategy="", budget=TagBudget())[0] == "我在呢。"
    assert clean_instruction("温柔关切，语速稍慢", seg)[0] == "温柔关切，语速稍慢"
    assert clean_instruction("温柔关切", SpeechSegment(text="Take your time, okay?"))[0] == "温柔关切"
    assert clean_instruction("请用粤语温柔地说", seg)[0] is None  # 语种由台词和音色决定
    w, _ = clean_weights({"calm": 0.5, "angry": 0.9, "happy": 0.3}, seg, "safety")
    assert w["angry"] == 0.15 and w["happy"] == 0.0 and w["calm"] == 0.5
    assert clean_weights({"calm": 0}, seg, "")[0] is None
    v = normalize_emo([0.9, 0, 0, 0, 0, 0, 0, 0.9])
    assert abs(sum(v) - 0.8) < 1e-3 and v[0] > v[7]  # calm 权重被压低（官方 webui 的加权）


# ---------------------------------------------------------------- 端到端（FakeLLM + fake 引擎）
def test_pipeline_multi_message_turn_and_per_part_synthesis(pipeline, fakes, settings):
    fakes["llm"].replies = [TWO]
    inst = pipeline.create_instance("study_buddy")
    turn = pipeline.run_turn(inst.id, text="今天复习了一整天，好累")
    v = turn.selected_variant()
    assert [p.purpose for p in v.parts] == ["comfort", "advise"] and v.reply_text == "\n".join(t for t, _ in TWO)
    script = pipeline.get_script(v.id)
    assert {s.part for s in script.segments} == {0, 1} and script.cues and script.cues.profile == "instruct"
    # 导演收到按条编号的句子，带每条的目的
    listing = fakes["llm"].last("director")[-1]["content"]
    assert "第 2 条消息（目的：建议）" in listing and "[2]" in listing
    v1, info = pipeline.synthesize(v.id, part=1)
    assert v1.part_audio(1) and v1.part_audio(0) is None and v1.audio_path is None
    assert (settings.audio_dir / v1.part_audio(1).audio_path).exists()
    texts = [p["text"] for p in fakes["workers"].worker_payloads()]
    assert texts == [TWO[1][0]]  # 只合成了第 2 条
    v2, info = pipeline.synthesize(v.id)
    assert all(v2.part_audio(i) for i in range(2)) and len(info["parts"]) == 2
    # 历史里能看到自己分条说过的话
    pipeline.run_turn(inst.id, text="好")
    assert any(TWO[1][0] in m["content"] for m in fakes["llm"].last("generate") if m["role"] == "assistant")


def test_speech_route_with_part_and_export(pipeline, fakes):
    from fastapi.testclient import TestClient

    from eqrole.export.script import instance_to_markdown
    from eqrole.server.app import create_app

    fakes["llm"].replies = [TWO]
    inst = pipeline.create_instance("study_buddy")
    turn = pipeline.run_turn(inst.id, text="好累")
    client = TestClient(create_app(pipeline))
    got = client.get(f"/api/instances/{inst.id}").json()["turns"][0]["variants"][0]
    assert len(got["parts"]) == 2 and got["audio_urls"] == [None, None]
    res = client.post(f"/api/variants/{turn.variants[0].id}/speech", json={"part": 0}).json()
    assert res["part"] == 0 and res["audio_url"] == res["variant"]["audio_urls"][0] and res["variant"]["audio_urls"][1] is None
    assert client.post(f"/api/variants/{turn.variants[0].id}/speech", json={"part": 5}).status_code == 400
    md = instance_to_markdown(pipeline.store.get_instance(inst.id), pipeline.catalog)
    assert "（1/2）" in md and "（2/2）" in md


def test_user_edited_script_resets_other_parts(pipeline, fakes):
    fakes["llm"].replies = [TWO]
    inst = pipeline.create_instance("study_buddy")
    v = pipeline.run_turn(inst.id, text="好累").selected_variant()
    pipeline.synthesize(v.id)
    script = pipeline.get_script(v.id)
    edited = script.model_copy(deep=True)
    edited.segments[0].emotion = "calm"
    v2, _ = pipeline.synthesize(v.id, edited, part=0)
    assert v2.part_audio(0) and v2.part_audio(1) is None and v2.speech_script.director == "user"
    assert v2.speech_script.cues is not None  # 按新标注重新生成了引擎输入


# ---------------------------------------------------------------- 适配器读取输入转换结果
def _cued(script: SpeechScript, engine: str, **cue) -> SpeechScript:
    script.cues = EngineCues(engine=engine, profile="x",
                             items=[SegmentCue(source_text=s.text, **cue) for s in script.segments])
    return script


def test_adapters_use_cues(pipeline, fakes):
    seg = SpeechSegment(text="慢慢来，不着急。", emotion="concerned", emotion_intensity=0.35)
    fish = _cued(SpeechScript(segments=[seg]), "fish_s2", tagged_text="[sigh] 慢慢来，[soft tone] 不着急。")
    _, info = pipeline.tts.render(fish, TTSBinding(engine="fish_s2", voice_id="xiaozhou_f"))
    body = fakes["workers"].requests[-1][2].decode("utf-8", "ignore")
    assert "[sigh] 慢慢来，[soft tone] 不着急。" in body and any("1/1 段使用了配音输入转换" in n for n in info.notes)
    idx = _cued(SpeechScript(segments=[seg]), "indextts25", emo_weights={"calm": 0.6, "melancholic": 0.3})
    pipeline.tts.render(idx, TTSBinding(engine="indextts25", voice_id="xiaozhou_f"))
    vec = fakes["workers"].worker_payloads()[-1]["emo_vector"]
    assert vec[5] > 0 and vec[7] > 0 and sum(vec) <= 0.8001
    stale = _cued(SpeechScript(segments=[seg]), "fish_s2", tagged_text="[sigh] 慢慢来，[soft tone] 不着急。")
    stale.segments[0] = seg.model_copy(update={"text": "慢慢来。"})  # 导演段被改过：转换作废
    segments, used = pipeline.tts.cued_segments(stale, "fish_s2")
    assert used == 0 and isinstance(segments[0], CuedSegment)


def test_qwen_audio_tags_rate_and_preset_params(pipeline):
    import httpx

    from eqrole.speech.audio_utils import pcm16_to_wav

    adapter = pipeline.tts.adapter("qwen_cloud_plus")
    adapter.settings.dashscope_api_key = "test"
    sent = []

    def handle(req):
        if req.method == "GET":
            return httpx.Response(200, content=pcm16_to_wav(bytes(480), 24000))
        sent.append(json.loads(req.content)["input"])
        return httpx.Response(200, json={"output": {"audio": {"url": "https://media.example/a.wav"}}})

    pipeline.tts.registry.engines["qwen_cloud_plus"].presets.append(
        {"id": "anhuan_sc", "preset": "longanhuan_v3.1", "name": "安欢 · 四川话", "params": {"language_hints": ["zh-sc"]}})
    seg = CuedSegment(text="我在呢。", speed=0.9, nonverbal="sigh",
                      cue=SegmentCue(source_text="我在呢。", tagged_text="[sighing]我在呢。", instruction="轻声安慰"))
    with httpx.Client(transport=httpx.MockTransport(handle)) as adapter.http:
        ref = pipeline.tts.registry.resolve_voice("qwen_cloud_plus", "anhuan_sc")
        audio = adapter.synthesize_segment(seg, ref, TTSBinding(engine="qwen_cloud_plus", voice_id="anhuan_sc"))
    inp = sent[0]
    assert inp["text"] == "[sighing]我在呢。" and inp["instruction"] == "轻声安慰" and inp["rate"] == 0.9
    assert inp["voice"] == "longanhuan_v3.1" and inp["language_hints"] == ["zh-sc"] and audio.native_speed


def test_v5_database_gains_part_columns(store, catalog):
    import sqlite3

    from eqrole.store import SCHEMA_VERSION, Store

    inst = store.create_instance(Instance(
        id=new_id("i"), card_id="study_buddy", card=catalog.role("study_buddy"), label="x",
        tts=TTSBinding(engine="fake", voice_id="tone_a")))
    t = store.add_turn(Turn(id=new_id("t"), instance_id=inst.id, idx=0, user_text="x"))
    store.add_variant(Variant(id=new_id("v"), turn_id=t.id, reply_text="y"))
    with sqlite3.connect(store.db_path) as conn:
        conn.execute("ALTER TABLE variants DROP COLUMN parts")
        conn.execute("ALTER TABLE variants DROP COLUMN audio_parts")
        conn.execute("PRAGMA user_version = 5")
    reopened = Store(store.db_path)
    v = reopened.get_instance(inst.id).turns[0].variants[0]
    assert v.parts is None and v.bubbles()[0].say == "y" and SCHEMA_VERSION == 6
    v2 = reopened.add_variant(Variant(id=new_id("v"), turn_id=t.id, reply_text="a\nb",
                                      parts=[ReplyPart(say="a"), ReplyPart(say="b", purpose="advise")]))
    assert reopened.get_variant(v2.id).parts[1].purpose == "advise"


def test_sentence_prep_attaches_to_director_segments():
    from eqrole.speech.prep import EnginePrep, SentencePrep

    sents = [(0, "一整天啊。"), (0, "先歇会儿。"), (1, "明天再整理吧？")]
    prep = SentencePrep(engine="fish_s2", profile="fish_tags", model="m", sentences=sents, cues=[
        SegmentCue(source_text="一整天啊。", tagged_text="[sigh] 一整天啊。", instruction="叹气",
                   emo_weights={k: 0.0 for k in ("happy", "angry", "sad", "afraid", "disgusted", "melancholic",
                                                 "surprised")} | {"calm": 0.6}),
        None,
        SegmentCue(source_text="明天再整理吧？", instruction="轻快")])
    script = SpeechScript(segments=[SpeechSegment(text="一整天啊。先歇会儿。", part=0),
                                    SpeechSegment(text="明天再整理吧？", part=1)])
    out = EnginePrep.attach(script, prep)
    a, b = out.cues.items
    assert a.tagged_text == "[sigh] 一整天啊。先歇会儿。" and a.instruction == "叹气" and a.emo_weights["calm"] == 0.6
    assert b.tagged_text is None and b.instruction == "轻快" and b.source_text == "明天再整理吧？"
    # 导演段切在句子中间（用户手改过）时不拼
    odd = SpeechScript(segments=[SpeechSegment(text="一整天", part=0), SpeechSegment(text="啊。先歇会儿。", part=0),
                                 SpeechSegment(text="明天再整理吧？", part=1)])
    assert EnginePrep.attach(odd, prep).cues is None


def test_plus_director_inline_controls_and_manual_replay(pipeline, fakes):
    import httpx

    from eqrole.agent.pipeline import PipelineError

    text = "我找了半天，原来就在手里。"
    tagged = "[curious]我找了半天，[mischievously][giggles]原来就在手里。"
    binding = TTSBinding(engine="qwen_cloud_plus", voice_id="longanlingxin_v3.1")
    pipeline.settings.dashscope_api_key = "test"
    inst = pipeline.create_instance("study_buddy", tts=binding)
    llm = fakes["llm"]
    llm.director_hook = lambda _: {"groups": [{"sentences": [0], "emotion": "playful", "nonverbal": "sigh"}]}
    llm.prep_hook = lambda _: {"items": [{"i": 0, "tagged_text": tagged, "instruction": "像朋友聊天"}]}
    turn = pipeline.store.add_turn(Turn(id=new_id("t"), instance_id=inst.id, user_text="钥匙呢？", idx=0))
    v = Variant(id=new_id("v"), turn_id=turn.id, reply_text=text)
    pipeline.store.add_variant(v)
    pipeline.store.select_variant(turn.id, v.id)
    script = pipeline.get_script(v.id)
    assert "自然分句" in llm.last("director")[0]["content"]
    assert "[giggles]" in llm.last("tts_prep")[0]["content"]
    assert script.cues.items[0].tagged_text == tagged
    assert script.segments[0].text == text
    sent = []

    def handle(req):
        if req.method == "GET":
            return httpx.Response(200, content=fakes["workers"].tone("一二三", 24000))
        sent.append(json.loads(req.content)["input"])
        return httpx.Response(200, json={"output": {"audio": {"url": "https://media.example/test.wav"}}})

    adapter = pipeline.tts.adapter(binding.engine)
    with httpx.Client(transport=httpx.MockTransport(handle)) as adapter.http:
        pipeline.synthesize(v.id)
        assert len(sent) == 1 and sent[0]["text"] == tagged and sent[0]["instruction"] == "像朋友聊天"
        before = len(llm.calls)
        manual = "我找了半天，[sighing][serious]原来就在手里。"
        script.segments[0].inline_text = manual
        changed, _ = pipeline.synthesize(v.id, script)
        assert changed.reply_text == text and sent[-1]["text"] == manual
        pipeline.synthesize(v.id)
        assert sent[-1]["text"] == manual and len(sent) == 3 and len(llm.calls) == before
        for invalid in ("我找了半天，改写台词。", "[bad]" + text, "[giggles][sighing]" + text):
            script.segments[0].inline_text = invalid
            with pytest.raises(PipelineError, match="行内读法"):
                pipeline.synthesize(v.id, script)
        assert len(sent) == 3 and pipeline.get_script(v.id).segments[0].inline_text == manual


def test_plus_merges_delivery_changes_and_preserves_boundaries(pipeline, monkeypatch):
    adapter = pipeline.tts.adapter("qwen_cloud_plus")
    binding = TTSBinding(engine="qwen_cloud_plus", voice_id="longanlingxin_v3.1")
    first = CuedSegment(text="我刚想起来，", emotion="serious", style="认真")
    second = CuedSegment(text="明天就放假啦！", emotion="happy", style="高兴", nonverbal="breath")
    group = [first, second]
    assert list(adapter.groups(group, binding, manual=False)) == [group]
    monkeypatch.setattr(adapter, "synthesize_segment", lambda seg, *_: seg)
    merged = adapter.synthesize_group(group, None, binding)
    assert merged.cue.tagged_text == "[serious]我刚想起来，[excited][gasp]明天就放假啦！"
    assert merged.text == first.text + second.text and merged.nonverbal is None
    for override in ({"part": 1}, {"speed": 0.9}, {"style": "耳语"}, {"emotion_intensity": 0.7}):
        pair = [first, second.model_copy(update=override)]
        assert len(list(adapter.groups(pair, binding, manual=False))) == 2
    first.pause_after_ms = 80
    assert len(list(adapter.groups(group, binding, manual=True))) == 2


def test_plus_voice_budget_and_safety():
    from eqrole.speech.prep.qwen_audio import prepare_qwen

    segs = [SpeechSegment(text="还在吗？", nonverbal="sigh"),
            SpeechSegment(text="Hey, you there?", part=0),
            SpeechSegment(text="好。", part=1, nonverbal="sigh"),
            SpeechSegment(text="等一下。", part=2, nonverbal="breath")]
    items = [SegmentCue(source_text=s.text, tagged_text=s.text) for s in segs]
    items[1].tagged_text = "Hey,[gasp]you there?"
    script = SpeechScript(segments=segs, cues=EngineCues(engine="qwen_cloud_plus", profile="qwen_audio", items=items))
    out = prepare_qwen(script, "qwen_cloud_plus", "listen")
    assert [c.tagged_text for c in out.cues.items] == ["还在吗？", "Hey, [gasp]you there?", "[sighing]好。", "等一下。"]
    safe = prepare_qwen(script, "qwen_cloud_plus", "safety")
    assert [c.tagged_text for c in safe.cues.items] == [s.text for s in segs]
    assert not any(s.nonverbal for s in safe.segments)
