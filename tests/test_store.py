import numpy as np
import pytest

from eqrole.schemas import (Instance, MemoryItem, Overrides, Perception, RenderInfo, SpeechScript,
                            SpeechSegment, StrategyPlan, Summary, TTSBinding, Turn, Variant, VoiceEvidence)
from eqrole.store import NotFound, new_id


def _instance(store, catalog, tags=("campus",)):
    card = catalog.role("study_buddy")
    return store.create_instance(Instance(id=new_id("i"), card_id=card.id, card=card, label="t",
                                          tts=TTSBinding(engine="fake", voice_id="tone_a"), scenario_id="comfort_exam_fail",
                                          tags=list(tags), canary="ZQ-x"))


def test_roundtrip(store, catalog):
    s = _instance(store, catalog)
    t = Turn(id=new_id("t"), instance_id=s.id, idx=0, episode=0, user_text="你好",
             voice_evidence=VoiceEvidence(available=True, sources=["prosody"]), perception=Perception())
    v = Variant(id=new_id("v"), turn_id=t.id, reply_text="嗨", note="清单",
                plan=StrategyPlan(primary="listen"),
                overrides=Overrides(strategy="listen"), latency_ms={"generate": 12})
    t.selected_variant_id = v.id
    store.add_turn(t)
    store.add_variant(v)
    got = store.get_instance(s.id)
    assert got.tags == ["campus"] and got.card.name == "林小舟" and got.canary == "ZQ-x"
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



def test_list_and_filters(store, catalog):
    a = _instance(store, catalog, ["campus"])
    _instance(store, catalog, ["weekend"])
    assert [x["id"] for x in store.list_instances(tag="campus")] == [a.id]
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
    store.add_variant(Variant(id=new_id("v"), turn_id=t.id, reply_text="y", audio_path="v.wav"))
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


def test_v3_upgrade_keeps_chat_and_memory(store, catalog):
    import sqlite3
    from contextlib import closing

    from eqrole.store import Store

    instance = _instance(store, catalog)
    turn = store.add_turn(Turn(id=new_id("t"), instance_id=instance.id, idx=0, user_text="老朋友你好"))
    variant = store.add_variant(Variant(id=new_id("v"), turn_id=turn.id, reply_text="好久不见", audio_path="saved.wav"))
    store.select_variant(turn.id, variant.id)
    item = store.add_memory(MemoryItem(id=new_id("m"), instance_id=instance.id, kind="preference", content="喜欢散步"))
    with closing(sqlite3.connect(store.db_path)) as db, db:
        db.execute("ALTER TABLE instances ADD COLUMN mode TEXT NOT NULL DEFAULT 'direct'")
        db.execute("ALTER TABLE variants ADD COLUMN mode TEXT NOT NULL DEFAULT 'direct'")
        db.execute("CREATE TABLE ratings (id TEXT)")
        db.execute("INSERT INTO ratings VALUES ('old_record')")
        db.execute("PRAGMA user_version = 3")

    migrated = Store(store.db_path)
    old = migrated.get_instance(instance.id)
    assert old.turns[0].selected_variant().audio_path == "saved.wav"
    assert migrated.get_memory(item.id).content == "喜欢散步"
    with closing(sqlite3.connect(store.db_path)) as db:
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
        assert not db.execute("SELECT 1 FROM sqlite_master WHERE name='ratings'").fetchone()
    backups = list(store.db_path.parent.glob(f"{store.db_path.name}.bak-v3-*"))
    assert len(backups) == 1
    with closing(sqlite3.connect(backups[0])) as backup:
        assert backup.execute("SELECT id FROM ratings").fetchone() == ("old_record",)
    Store(store.db_path)
    assert backups == list(store.db_path.parent.glob(f"{store.db_path.name}.bak-v3-*"))


def test_v4_database_gains_model_columns(store, catalog, tmp_path):
    import sqlite3

    from eqrole.schemas import LLMBinding
    from eqrole.store import SCHEMA_VERSION, Store

    inst = _instance(store, catalog)
    t = store.add_turn(Turn(id=new_id("t"), instance_id=inst.id, idx=0, user_text="x"))
    store.add_variant(Variant(id=new_id("v"), turn_id=t.id, reply_text="y", models={"understanding": "qwen3.8-flash"}))
    with sqlite3.connect(store.db_path) as conn:  # 退回 v4 结构
        conn.execute("ALTER TABLE instances DROP COLUMN llm")
        conn.execute("ALTER TABLE variants DROP COLUMN models")
        conn.execute("ALTER TABLE variants DROP COLUMN parts")
        conn.execute("ALTER TABLE variants DROP COLUMN audio_parts")
        conn.execute("PRAGMA user_version = 4")
    reopened = Store(store.db_path)
    got = reopened.get_instance(inst.id)
    assert got.llm == LLMBinding() and got.turns[0].variants[0].models == {}
    assert sqlite3.connect(store.db_path).execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION == 6
    gem = reopened.create_instance(Instance(id=new_id("i"), card_id="study_buddy", card=inst.card, label="g",
                                            tts=inst.tts, llm=LLMBinding(understanding="gemini")))
    assert reopened.get_instance(gem.id).llm.understanding == "gemini"
