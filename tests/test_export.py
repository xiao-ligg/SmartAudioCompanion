from eqrole.export.drama import build_drama
from eqrole.export.script import instance_to_markdown
from eqrole.speech.audio_utils import read_wav


def test_script_and_drama_export(pipeline, fakes):
    inst = pipeline.create_instance("study_buddy", scenario_id="comfort_exam_fail")
    sc = pipeline.catalog.scenario("comfort_exam_fail")
    for st in sc.turns[:2]:
        pipeline.run_turn(inst.id, text=st.user, voice_hint=st.voice_hint)
    md = instance_to_markdown(pipeline.store.get_instance(inst.id), pipeline.catalog)
    assert md.count("**用户**") == 2 and "策略：安慰" in md and "分层记忆" in md

    out = build_drama(pipeline, inst.id, gap_s=0.1)
    x, sr = read_wav(out.read_bytes())
    assert sr == 24000 and len(x) > 0
    user_calls = [p for p in fakes["workers"].worker_payloads() if p["voice"] == "tone_b"]  # 引擎清单里的 user_voice
    assert len(user_calls) == 2 and "低落" in user_calls[0]["instruct"]  # 按 voice_hint 情绪调整语气
