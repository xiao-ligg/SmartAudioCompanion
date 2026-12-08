import numpy as np
import pytest

from eqrole.schemas import (Instance, MemoryItem, Overrides, Perception, Rating, RenderInfo, SpeechScript,
                            SpeechSegment, StrategyPlan, Summary, TTSBinding, Turn, Variant, VoiceEvidence)
from eqrole.store import NotFound, new_id


def _instance(store, catalog, tags=("exp:a",)):
    card = catalog.role("study_buddy")
    return store.create_instance(Instance(id=new_id("i"), card_id=card.id, card=card, label="t",
                                          tts=TTSBinding(engine="fake", voice_id="tone_a"), scenario_id="comfort_exam_fail",
                                          tags=list(tags), canary="ZQ-x"))


def test_roundtrip(store, catalog):
    s = _instance(store, catalog)
    t = Turn(id=new_id("t"), instance_id=s.id, idx=0, episode=0, user_text="你好",
             voice_evidence=VoiceEvidence(available=True, sources=["prosody"]), perception=Perception())
    v = Variant(id=new_id("v"), turn_id=t.id, mode="strategy", reply_text="嗨", note="清单",
                plan=StrategyPlan(primary="listen"),
                overrides=Overrides(strategy="listen"), latency_ms={"generate": 12})
    t.selected_variant_id = v.id
    store.add_turn(t)
    store.add_variant(v)
    got = store.get_instance(s.id)
    assert got.tags == ["exp:a"] and got.card.name == "林小舟" and got.canary == "ZQ-x"
    gt = got.turns[0]
    assert gt.voice_evidence.sources == ["prosody"]
    gv = gt.selected_variant()
    assert gv.plan.primary == "listen" and gv.latency_ms == {"generate": 12} and got.tts.voice_id == "tone_a"
    assert gv.note == "清单"

    script = SpeechScript(segments=[SpeechSegment(text="嗨")])
    store.update_variant_script(v.id, script)
    assert store.get_variant(v.id).speech_script.segments[0].text == "嗨"
    render = RenderInfo(engine="fake", voice_id="tone_a", sample_rate=24000, duration_s=1.0, infer_ms=10, rtf=0.01)
    store.update_variant_speech(v.id, "a.wav", script, render, {"tts": 5})
    gv = store.get_variant(v.id)
    assert gv.audio_path == "a.wav" and gv.render.engine == "fake" and gv.latency_ms == {"tts": 5}

    r = store.add_rating(Rating(id=new_id("r"), variant_id=v.id, scores={"helpfulness": 4}))
    assert store.ratings_for([v.id])[0].id == r.id


def test_list_and_filters(store, catalog):
    a = _instance(store, catalog, ["exp:a"])
    _instance(store, catalog, ["exp:b"])
    assert [x["id"] for x in store.list_instances(tag="exp:a")] == [a.id]
    assert len(store.list_instances(scenario_id="comfort_exam_fail")) == 2


def test_select_variant_validates(store, catalog):
    s = _instance(store, catalog)
    t = store.add_turn(Turn(id=new_id("t"), instance_id=s.id, idx=0, user_text="x"))
    with pytest.raises(NotFound):
        store.select_variant(t.id, "v_missing")
    with pytest.raises(NotFound):
        store.get_instance("i_missing")


def test_memory_roundtrip_and_cascade(store, catalog):
    s = _instance(store, catalog)
    t = store.add_turn(Turn(id=new_id("t"), instance_id=s.id, idx=0, user_text="x", user_audio_path="u.wav"))
    store.add_variant(Variant(id=new_id("v"), turn_id=t.id, mode="direct", reply_text="y", audio_path="v.wav"))
    m = store.add_memory(MemoryItem(id=new_id("m"), instance_id=s.id, kind="event", content="对方后天考高数",
                                    event_date="2026-12-12"), np.ones(4, dtype=np.float32) / 2, "fake")
    rows = store.list_memories(s.id, with_embeddings=True)
    assert rows[0][0].id == m.id and rows[0][2] == "fake" and rows[0][1].shape == (4,)
    store.update_memory(m.id, pinned=True, evidence=["后天考高数"])
    got = store.get_memory(m.id)
    assert got.pinned and got.evidence == ["后天考高数"]
    store.mark_memories_used([m.id], "2026-12-10T00:00:00+00:00")
    assert store.get_memory(m.id).use_count == 1
    store.add_summary(Summary(id=new_id("sm"), instance_id=s.id, level="segment", episode=0, turn_from=0, turn_to=5,
                              content="摘要"))
    store.log_memory(s.id, "add", "user", memory_id=m.id)
    assert store.memory_log(s.id)[0]["op"] == "add"
    with pytest.raises(ValueError):
        store.update_memory(m.id, embedding_model="x")

    files = store.delete_instance(s.id)
    assert sorted(files) == ["u.wav", "v.wav"]
    with pytest.raises(NotFound):
        store.get_turn(t.id)
    with pytest.raises(NotFound):
        store.get_memory(m.id)
    assert store.list_summaries(s.id) == [] and store.memory_log(s.id) == []


def test_old_database_is_backed_up(tmp_path):
    import sqlite3

    from eqrole.store import SCHEMA_VERSION, Store

    db = tmp_path / "eqrole.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE instances (id TEXT, tts_provider TEXT)")
    conn.execute("INSERT INTO instances VALUES ('i_old', 'doubao')")
    conn.commit()
    conn.close()
    Store(db)
    backups = list(tmp_path.glob("eqrole.db.bak-v*"))
    assert len(backups) == 1
    assert sqlite3.connect(backups[0]).execute("SELECT id FROM instances").fetchone()[0] == "i_old"  # 旧数据保留
    assert sqlite3.connect(db).execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION


def test_comparison_and_listen_ratings(store):
    cid = store.create_comparison("测试", {"engines": ["fake"]})
    sid = store.add_tts_sample(cid, item_idx=0, item_key="k", text="你好", engine="fake", voice_id="tone_a",
                               director="rules", script=None, audio_path="a.wav", render=None, metrics={"cer": 0.0})
    store.add_listen_rating(sid, "张三", {"naturalness": 4}, best=True)
    data = store.get_comparison(cid)
    assert data["samples"][0]["metrics"] == {"cer": 0.0}
    assert store.listen_ratings(cid)[0]["engine"] == "fake"
    assert store.list_comparisons()[0]["n_ratings"] == 1
    with pytest.raises(NotFound):
        store.add_listen_rating("smp_nope", "x", {})
