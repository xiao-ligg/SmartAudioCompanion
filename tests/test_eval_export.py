from eqrole.eval.judge import DIMS, compare_instances, judge_instance
from eqrole.eval.report import collect_rows, summarize, write_csv
from eqrole.eval.runner import run_experiment
from eqrole.export.drama import build_drama
from eqrole.export.script import instance_to_markdown
from eqrole.speech.audio_utils import read_wav


def test_ab_experiment_judge_and_report(pipeline, tmp_path):
    exp = run_experiment(pipeline, scenario_ids=["disagree_all_nighter"], exp_id="t1", log=lambda *_: None)
    runs = {r["mode"]: r["instance_id"] for r in exp["runs"]}
    assert set(runs) == {"direct", "strategy"}
    inst = pipeline.store.get_instance(runs["strategy"])
    assert len(inst.turns) == 3 and "exp:t1" in inst.tags and "mem:layered" in inst.tags
    assert inst.turns[0].voice_evidence.simulated  # 情境脚本的模拟声音证据

    res = judge_instance(pipeline, runs["strategy"])
    assert len(res) == 3 and set(res[0]["scores"]) == set(DIMS)
    assert res[0]["expected_strategy"] == "disagree"
    judge_instance(pipeline, runs["direct"])

    pairs = compare_instances(pipeline, runs["strategy"], runs["direct"])
    # FakeLLM 总是回答 A：交换位置后结论不一致 → 平局（位置偏差被抵消）
    assert len(pairs) == 3 and all(p["winner"] == "tie" for p in pairs)

    rows = collect_rows(pipeline.store, pipeline.catalog, "t1")
    assert len(rows) == 6 and all("llm_helpfulness" in r for r in rows)
    assert {r["memory_mode"] for r in rows} == {"layered"}
    md = summarize(rows, [{"winner_mode": "tie"}])
    assert "策略规划 · 分层记忆" in md and "直接提示" in md and "平局" in md and "记忆运用" in md
    assert write_csv(rows, tmp_path / "r.csv").read_text(encoding="utf-8-sig").startswith("exp_id")


def test_multi_episode_scenario_uses_simulated_time(pipeline, fakes):
    exp = run_experiment(pipeline, scenario_ids=["memory_exam_followup"], modes=["strategy"],
                         memory_modes=["layered", "window"], exp_id="m1", log=lambda *_: None)
    by_mem = {r["memory_mode"]: pipeline.store.get_instance(r["instance_id"]) for r in exp["runs"]}
    layered = by_mem["layered"]
    assert [t.episode for t in layered.turns] == [0] * 9 + [1, 1]
    first_of_ep2 = layered.turns[9].selected_variant()
    assert "2 天" in first_of_ep2.memory_trace.gap_note
    assert by_mem["window"].turns[9].selected_variant().memory_trace.mode == "window"
    # 对照组不抽取、不摘要
    assert pipeline.store.list_summaries(by_mem["window"].id) == []
    assert pipeline.store.list_memories(by_mem["window"].id) == []
    # 收尾上一次聊天（情节摘要）在第二次聊天开始时完成
    assert any(s.level == "episode" for s in pipeline.store.list_summaries(layered.id))
    hist = __import__("eqrole.eval.judge", fromlist=["history_text"]).history_text(layered, 10, "林小舟")
    assert "新的一次聊天" in hist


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
