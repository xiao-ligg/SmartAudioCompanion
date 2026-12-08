"""SQLite 持久化：角色实例、轮次、回复版本、评分，分层记忆（条目、摘要、变更日志），
以及 TTS 受控比较与盲听评分。

结构化字段以 JSON 存储；记忆向量以 float32 BLOB 存储。对话相关的表都通过外键挂在 instances 上，
删除实例时级联删除。库结构版本记在 PRAGMA user_version；遇到旧版本的库会改名备份后新建（不删数据）。
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

import numpy as np

from .schemas import (GuardReport, Instance, MemoryItem, MemoryTrace, Overrides, Perception, Rating, RenderInfo,
                      RoleCard, SpeechScript, StrategyPlan, Summary, TTSBinding, Turn, Variant, VoiceEvidence,
                      now_iso)

log = logging.getLogger(__name__)
SCHEMA_VERSION = 3

SCHEMA = """
CREATE TABLE IF NOT EXISTS instances (
    id TEXT PRIMARY KEY, card_id TEXT NOT NULL, card TEXT NOT NULL, label TEXT NOT NULL, tts TEXT NOT NULL,
    mode TEXT NOT NULL, memory_mode TEXT NOT NULL, scenario_id TEXT, tags TEXT, canary TEXT,
    created_at TEXT NOT NULL, last_active_at TEXT
);
CREATE TABLE IF NOT EXISTS turns (
    id TEXT PRIMARY KEY, instance_id TEXT NOT NULL REFERENCES instances(id) ON DELETE CASCADE,
    idx INTEGER NOT NULL, episode INTEGER NOT NULL DEFAULT 0, user_text TEXT NOT NULL, user_audio TEXT,
    voice_evidence TEXT, perception TEXT, selected_variant_id TEXT, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS variants (
    id TEXT PRIMARY KEY, turn_id TEXT NOT NULL REFERENCES turns(id) ON DELETE CASCADE,
    mode TEXT NOT NULL, plan TEXT, reply_text TEXT NOT NULL, note TEXT, audio_path TEXT, speech_script TEXT,
    render TEXT, overrides TEXT, latency TEXT, memory_trace TEXT, guard TEXT, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS ratings (
    id TEXT PRIMARY KEY, variant_id TEXT NOT NULL REFERENCES variants(id) ON DELETE CASCADE,
    rater TEXT NOT NULL, scores TEXT, notes TEXT, extra TEXT, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS memories (
    id TEXT PRIMARY KEY, instance_id TEXT NOT NULL REFERENCES instances(id) ON DELETE CASCADE,
    kind TEXT NOT NULL, content TEXT NOT NULL, evidence TEXT, source_turn_ids TEXT, source_idx INTEGER NOT NULL,
    importance INTEGER NOT NULL, confidence REAL NOT NULL, origin TEXT NOT NULL, sensitive INTEGER NOT NULL,
    pinned INTEGER NOT NULL, status TEXT NOT NULL, supersedes TEXT, event_date TEXT, use_count INTEGER NOT NULL,
    last_used_at TEXT, user_edited INTEGER NOT NULL, embedding BLOB, embed_model TEXT,
    created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS summaries (
    id TEXT PRIMARY KEY, instance_id TEXT NOT NULL REFERENCES instances(id) ON DELETE CASCADE,
    level TEXT NOT NULL, episode INTEGER NOT NULL, turn_from INTEGER NOT NULL, turn_to INTEGER NOT NULL,
    content TEXT NOT NULL, embedding BLOB, embed_model TEXT, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS memory_log (
    id TEXT PRIMARY KEY, instance_id TEXT NOT NULL REFERENCES instances(id) ON DELETE CASCADE,
    memory_id TEXT, op TEXT NOT NULL, actor TEXT NOT NULL, detail TEXT, turn_id TEXT, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS tts_comparisons (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, config TEXT, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS tts_samples (
    id TEXT PRIMARY KEY, comparison_id TEXT NOT NULL REFERENCES tts_comparisons(id) ON DELETE CASCADE,
    item_idx INTEGER NOT NULL, item_key TEXT, text TEXT NOT NULL, engine TEXT NOT NULL, voice_id TEXT,
    director TEXT NOT NULL, script TEXT, audio_path TEXT, render TEXT, metrics TEXT, error TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS listen_ratings (
    id TEXT PRIMARY KEY, sample_id TEXT NOT NULL REFERENCES tts_samples(id) ON DELETE CASCADE,
    rater TEXT NOT NULL, scores TEXT, best INTEGER NOT NULL DEFAULT 0, notes TEXT, created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_turns_instance ON turns(instance_id, idx);
CREATE INDEX IF NOT EXISTS idx_tts_samples_cmp ON tts_samples(comparison_id, item_idx);
CREATE INDEX IF NOT EXISTS idx_variants_turn ON variants(turn_id);
CREATE INDEX IF NOT EXISTS idx_ratings_variant ON ratings(variant_id);
CREATE INDEX IF NOT EXISTS idx_memories_instance ON memories(instance_id, status);
CREATE INDEX IF NOT EXISTS idx_summaries_instance ON summaries(instance_id, level);
CREATE INDEX IF NOT EXISTS idx_memlog_instance ON memory_log(instance_id, created_at);
"""

MEMORY_FIELDS = ("kind", "content", "evidence", "source_turn_ids", "source_idx", "importance", "confidence",
                 "origin", "sensitive", "pinned", "status", "supersedes", "event_date", "use_count",
                 "last_used_at", "user_edited", "updated_at")


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


class NotFound(KeyError):
    pass


def _dump(model) -> Optional[str]:
    if model is None:
        return None
    if hasattr(model, "model_dump_json"):
        return model.model_dump_json()
    return json.dumps(model, ensure_ascii=False)


def _load(cls, raw: Optional[str]):
    return cls.model_validate_json(raw) if raw else None


def _vec_to_blob(v: Optional[np.ndarray]) -> Optional[bytes]:
    return None if v is None else np.asarray(v, dtype=np.float32).tobytes()


def _blob_to_vec(b: Optional[bytes]) -> Optional[np.ndarray]:
    return None if b is None else np.frombuffer(b, dtype=np.float32)


class Store:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._migrate_if_old()
        with self._conn() as c:
            c.executescript(SCHEMA)
            c.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    def _migrate_if_old(self) -> None:
        """旧版本的库（结构不兼容）改名备份后新建。"""
        if not self.db_path.exists():
            return
        conn = sqlite3.connect(self.db_path)
        try:
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            has_tables = conn.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='table'").fetchone()[0]
        finally:
            conn.close()
        if has_tables and version < SCHEMA_VERSION:
            backup = self.db_path.with_name(f"{self.db_path.name}.bak-v{version or 2}-{int(time.time())}")
            for suffix in ("", "-wal", "-shm"):
                src = Path(str(self.db_path) + suffix)
                if src.exists():
                    src.rename(Path(str(backup) + suffix))
            log.warning("数据库结构已升级（v%s → v%s），旧库已备份为 %s", version, SCHEMA_VERSION, backup.name)

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")
        try:
            with self._lock:
                yield conn
                conn.commit()
        finally:
            conn.close()

    # ------------------------------------------------------------ instances
    def create_instance(self, inst: Instance) -> Instance:
        with self._conn() as c:
            c.execute("INSERT INTO instances VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                      (inst.id, inst.card_id, inst.card.model_dump_json(), inst.label, inst.tts.model_dump_json(),
                       inst.mode, inst.memory_mode, inst.scenario_id, json.dumps(inst.tags, ensure_ascii=False),
                       inst.canary, inst.created_at, inst.last_active_at))
        return inst

    def _instance_from_row(self, r: sqlite3.Row) -> Instance:
        return Instance(id=r["id"], card_id=r["card_id"], card=RoleCard.model_validate_json(r["card"]),
                        label=r["label"], tts=TTSBinding.model_validate_json(r["tts"]), mode=r["mode"],
                        memory_mode=r["memory_mode"], scenario_id=r["scenario_id"],
                        tags=json.loads(r["tags"] or "[]"), canary=r["canary"] or "", created_at=r["created_at"],
                        last_active_at=r["last_active_at"])

    def list_instances(self, *, tag: Optional[str] = None, scenario_id: Optional[str] = None,
                       limit: int = 500) -> list[dict]:
        sql = ("SELECT i.*, "
               "(SELECT COUNT(*) FROM turns t WHERE t.instance_id = i.id) AS n_turns, "
               "(SELECT COUNT(*) FROM memories m WHERE m.instance_id = i.id AND m.status = 'active') AS n_memories, "
               "(SELECT t.user_text FROM turns t WHERE t.instance_id = i.id ORDER BY t.idx DESC LIMIT 1) AS last_text "
               "FROM instances i WHERE 1=1")
        args: list = []
        if scenario_id:
            sql += " AND i.scenario_id = ?"
            args.append(scenario_id)
        if tag:
            sql += " AND i.tags LIKE ?"
            args.append(f'%"{tag}"%')
        sql += " ORDER BY COALESCE(i.last_active_at, i.created_at) DESC LIMIT ?"
        args.append(limit)
        with self._conn() as c:
            rows = c.execute(sql, args).fetchall()
        out = []
        for r in rows:
            inst = self._instance_from_row(r)
            d = inst.model_dump(exclude={"turns", "card", "canary"})
            d.update(card_name=inst.card.name, card_identity=inst.card.identity, n_turns=r["n_turns"],
                     n_memories=r["n_memories"], last_text=r["last_text"])
            out.append(d)
        return out

    def get_instance(self, instance_id: str, *, with_turns: bool = True) -> Instance:
        with self._conn() as c:
            r = c.execute("SELECT * FROM instances WHERE id = ?", (instance_id,)).fetchone()
            if r is None:
                raise NotFound(f"角色实例不存在：{instance_id}")
            inst = self._instance_from_row(r)
            if with_turns:
                trows = c.execute("SELECT * FROM turns WHERE instance_id = ? ORDER BY idx",
                                  (instance_id,)).fetchall()
                variants = self._variants_for(c, [t["id"] for t in trows])
                inst.turns = [self._turn_from_row(t, variants.get(t["id"], [])) for t in trows]
        return inst

    def touch_instance(self, instance_id: str, ts: str) -> None:
        with self._conn() as c:
            c.execute("UPDATE instances SET last_active_at = ? WHERE id = ?", (ts, instance_id))

    def delete_instance(self, instance_id: str) -> list[str]:
        """删除实例及其全部数据，返回需要清理的音频文件名。"""
        with self._conn() as c:
            if c.execute("SELECT 1 FROM instances WHERE id = ?", (instance_id,)).fetchone() is None:
                raise NotFound(f"角色实例不存在：{instance_id}")
            files = [r[0] for r in c.execute(
                "SELECT user_audio FROM turns WHERE instance_id = ? AND user_audio IS NOT NULL "
                "UNION ALL SELECT v.audio_path FROM variants v JOIN turns t ON v.turn_id = t.id "
                "WHERE t.instance_id = ? AND v.audio_path IS NOT NULL", (instance_id, instance_id)).fetchall()]
            c.execute("DELETE FROM instances WHERE id = ?", (instance_id,))
        return files

    # ------------------------------------------------------------ turns
    def _turn_from_row(self, r: sqlite3.Row, variants: list[Variant]) -> Turn:
        return Turn(id=r["id"], instance_id=r["instance_id"], idx=r["idx"], episode=r["episode"],
                    user_text=r["user_text"], user_audio_path=r["user_audio"],
                    voice_evidence=_load(VoiceEvidence, r["voice_evidence"]),
                    perception=_load(Perception, r["perception"]), selected_variant_id=r["selected_variant_id"],
                    created_at=r["created_at"], variants=variants)

    def add_turn(self, turn: Turn) -> Turn:
        with self._conn() as c:
            c.execute("INSERT INTO turns VALUES (?,?,?,?,?,?,?,?,?,?)",
                      (turn.id, turn.instance_id, turn.idx, turn.episode, turn.user_text, turn.user_audio_path,
                       _dump(turn.voice_evidence), _dump(turn.perception), turn.selected_variant_id,
                       turn.created_at))
        return turn

    def get_turn(self, turn_id: str) -> Turn:
        with self._conn() as c:
            r = c.execute("SELECT * FROM turns WHERE id = ?", (turn_id,)).fetchone()
            if r is None:
                raise NotFound(f"轮次不存在：{turn_id}")
            return self._turn_from_row(r, self._variants_for(c, [turn_id]).get(turn_id, []))

    def update_turn_perception(self, turn_id: str, perception: Perception) -> None:
        with self._conn() as c:
            c.execute("UPDATE turns SET perception = ? WHERE id = ?", (_dump(perception), turn_id))

    def select_variant(self, turn_id: str, variant_id: str) -> None:
        with self._conn() as c:
            ok = c.execute("SELECT 1 FROM variants WHERE id = ? AND turn_id = ?", (variant_id, turn_id)).fetchone()
            if not ok:
                raise NotFound(f"版本 {variant_id} 不属于轮次 {turn_id}")
            c.execute("UPDATE turns SET selected_variant_id = ? WHERE id = ?", (variant_id, turn_id))

    # ------------------------------------------------------------ variants
    def _variant_from_row(self, r: sqlite3.Row) -> Variant:
        return Variant(id=r["id"], turn_id=r["turn_id"], mode=r["mode"], plan=_load(StrategyPlan, r["plan"]),
                       reply_text=r["reply_text"], note=r["note"], audio_path=r["audio_path"],
                       speech_script=_load(SpeechScript, r["speech_script"]), render=_load(RenderInfo, r["render"]),
                       overrides=_load(Overrides, r["overrides"]),
                       latency_ms=json.loads(r["latency"] or "{}"),
                       memory_trace=_load(MemoryTrace, r["memory_trace"]), guard=_load(GuardReport, r["guard"]),
                       created_at=r["created_at"])

    def _variants_for(self, c: sqlite3.Connection, turn_ids: list[str]) -> dict[str, list[Variant]]:
        if not turn_ids:
            return {}
        marks = ",".join("?" * len(turn_ids))
        rows = c.execute(f"SELECT * FROM variants WHERE turn_id IN ({marks}) ORDER BY created_at, rowid",
                         turn_ids).fetchall()
        out: dict[str, list[Variant]] = {}
        for r in rows:
            out.setdefault(r["turn_id"], []).append(self._variant_from_row(r))
        return out

    def add_variant(self, v: Variant) -> Variant:
        with self._conn() as c:
            c.execute("INSERT INTO variants VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                      (v.id, v.turn_id, v.mode, _dump(v.plan), v.reply_text, v.note, v.audio_path,
                       _dump(v.speech_script), _dump(v.render), _dump(v.overrides), json.dumps(v.latency_ms),
                       _dump(v.memory_trace), _dump(v.guard), v.created_at))
        return v

    def get_variant(self, variant_id: str) -> Variant:
        with self._conn() as c:
            r = c.execute("SELECT * FROM variants WHERE id = ?", (variant_id,)).fetchone()
        if r is None:
            raise NotFound(f"版本不存在：{variant_id}")
        return self._variant_from_row(r)

    def update_variant_script(self, variant_id: str, script: SpeechScript) -> None:
        with self._conn() as c:
            c.execute("UPDATE variants SET speech_script = ? WHERE id = ?", (_dump(script), variant_id))

    def update_variant_speech(self, variant_id: str, audio_path: str, script: SpeechScript, render: RenderInfo,
                              latency_ms: dict[str, int]) -> None:
        with self._conn() as c:
            c.execute("UPDATE variants SET audio_path = ?, speech_script = ?, render = ?, latency = ? WHERE id = ?",
                      (audio_path, _dump(script), _dump(render), json.dumps(latency_ms), variant_id))

    # ------------------------------------------------------------ ratings
    def add_rating(self, rating: Rating) -> Rating:
        with self._conn() as c:
            c.execute("INSERT INTO ratings VALUES (?,?,?,?,?,?,?)",
                      (rating.id, rating.variant_id, rating.rater, json.dumps(rating.scores), rating.notes,
                       json.dumps(rating.extra, ensure_ascii=False), rating.created_at))
        return rating

    def ratings_for(self, variant_ids: list[str]) -> list[Rating]:
        if not variant_ids:
            return []
        marks = ",".join("?" * len(variant_ids))
        with self._conn() as c:
            rows = c.execute(f"SELECT * FROM ratings WHERE variant_id IN ({marks}) ORDER BY created_at",
                             variant_ids).fetchall()
        return [Rating(id=r["id"], variant_id=r["variant_id"], rater=r["rater"], scores=json.loads(r["scores"] or "{}"),
                       notes=r["notes"] or "", extra=json.loads(r["extra"] or "{}"), created_at=r["created_at"])
                for r in rows]

    # ------------------------------------------------------------ memories
    @staticmethod
    def _memory_from_row(r: sqlite3.Row) -> MemoryItem:
        return MemoryItem(id=r["id"], instance_id=r["instance_id"], kind=r["kind"], content=r["content"],
                          evidence=json.loads(r["evidence"] or "[]"),
                          source_turn_ids=json.loads(r["source_turn_ids"] or "[]"), source_idx=r["source_idx"],
                          importance=r["importance"], confidence=r["confidence"], origin=r["origin"],
                          sensitive=bool(r["sensitive"]), pinned=bool(r["pinned"]), status=r["status"],
                          supersedes=r["supersedes"], event_date=r["event_date"], use_count=r["use_count"],
                          last_used_at=r["last_used_at"], user_edited=bool(r["user_edited"]),
                          created_at=r["created_at"], updated_at=r["updated_at"])

    def add_memory(self, m: MemoryItem, embedding: Optional[np.ndarray] = None,
                   embed_model: Optional[str] = None) -> MemoryItem:
        with self._conn() as c:
            c.execute("INSERT INTO memories VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                      (m.id, m.instance_id, m.kind, m.content, json.dumps(m.evidence, ensure_ascii=False),
                       json.dumps(m.source_turn_ids), m.source_idx, m.importance, m.confidence, m.origin,
                       int(m.sensitive), int(m.pinned), m.status, m.supersedes, m.event_date, m.use_count,
                       m.last_used_at, int(m.user_edited), _vec_to_blob(embedding), embed_model,
                       m.created_at, m.updated_at))
        return m

    def get_memory(self, memory_id: str) -> MemoryItem:
        with self._conn() as c:
            r = c.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
        if r is None:
            raise NotFound(f"记忆不存在：{memory_id}")
        return self._memory_from_row(r)

    def update_memory(self, memory_id: str, *, embedding: Optional[np.ndarray] = None,
                      embed_model: Optional[str] = None, **fields: Any) -> MemoryItem:
        unknown = set(fields) - set(MEMORY_FIELDS)
        if unknown:
            raise ValueError(f"未知记忆字段：{unknown}")
        fields.setdefault("updated_at", now_iso())
        sets, args = [], []
        for k, v in fields.items():
            if k in ("evidence", "source_turn_ids"):
                v = json.dumps(v, ensure_ascii=False)
            elif k in ("sensitive", "pinned", "user_edited"):
                v = int(bool(v))
            sets.append(f"{k} = ?")
            args.append(v)
        if embedding is not None:
            sets += ["embedding = ?", "embed_model = ?"]
            args += [_vec_to_blob(embedding), embed_model]
        with self._conn() as c:
            n = c.execute(f"UPDATE memories SET {', '.join(sets)} WHERE id = ?", (*args, memory_id)).rowcount
        if not n:
            raise NotFound(f"记忆不存在：{memory_id}")
        return self.get_memory(memory_id)

    def list_memories(self, instance_id: str, statuses: Optional[tuple[str, ...]] = ("active",),
                      with_embeddings: bool = False) -> list:
        """with_embeddings=True 时返回 [(MemoryItem, 向量或 None, embed_model)]。"""
        sql = "SELECT * FROM memories WHERE instance_id = ?"
        args: list = [instance_id]
        if statuses:
            sql += f" AND status IN ({','.join('?' * len(statuses))})"
            args += list(statuses)
        sql += " ORDER BY created_at, rowid"
        with self._conn() as c:
            rows = c.execute(sql, args).fetchall()
        if with_embeddings:
            return [(self._memory_from_row(r), _blob_to_vec(r["embedding"]), r["embed_model"]) for r in rows]
        return [self._memory_from_row(r) for r in rows]

    def mark_memories_used(self, ids: list[str], ts: str) -> None:
        if not ids:
            return
        with self._conn() as c:
            c.executemany("UPDATE memories SET use_count = use_count + 1, last_used_at = ? WHERE id = ?",
                          [(ts, i) for i in ids])

    # ------------------------------------------------------------ summaries
    def add_summary(self, s: Summary, embedding: Optional[np.ndarray] = None,
                    embed_model: Optional[str] = None) -> Summary:
        with self._conn() as c:
            c.execute("INSERT INTO summaries VALUES (?,?,?,?,?,?,?,?,?,?)",
                      (s.id, s.instance_id, s.level, s.episode, s.turn_from, s.turn_to, s.content,
                       _vec_to_blob(embedding), embed_model, s.created_at))
        return s

    def list_summaries(self, instance_id: str, with_embeddings: bool = False) -> list:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM summaries WHERE instance_id = ? ORDER BY turn_from, rowid",
                             (instance_id,)).fetchall()
        out = []
        for r in rows:
            s = Summary(id=r["id"], instance_id=r["instance_id"], level=r["level"], episode=r["episode"],
                        turn_from=r["turn_from"], turn_to=r["turn_to"], content=r["content"],
                        created_at=r["created_at"])
            out.append((s, _blob_to_vec(r["embedding"]), r["embed_model"]) if with_embeddings else s)
        return out

    def update_summary_embedding(self, summary_id: str, embedding: np.ndarray, embed_model: str) -> None:
        with self._conn() as c:
            c.execute("UPDATE summaries SET embedding = ?, embed_model = ? WHERE id = ?",
                      (_vec_to_blob(embedding), embed_model, summary_id))

    # ------------------------------------------------------------ memory log
    def log_memory(self, instance_id: str, op: str, actor: str, *, memory_id: Optional[str] = None,
                   detail: Optional[dict] = None, turn_id: Optional[str] = None, ts: Optional[str] = None) -> None:
        with self._conn() as c:
            c.execute("INSERT INTO memory_log VALUES (?,?,?,?,?,?,?,?)",
                      (new_id("ml"), instance_id, memory_id, op, actor,
                       json.dumps(detail or {}, ensure_ascii=False), turn_id, ts or now_iso()))

    def memory_log(self, instance_id: str, limit: int = 200) -> list[dict]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM memory_log WHERE instance_id = ? ORDER BY created_at DESC, rowid DESC "
                             "LIMIT ?", (instance_id, limit)).fetchall()
        return [{"id": r["id"], "memory_id": r["memory_id"], "op": r["op"], "actor": r["actor"],
                 "detail": json.loads(r["detail"] or "{}"), "turn_id": r["turn_id"], "created_at": r["created_at"]}
                for r in rows]

    # ------------------------------------------------------------ TTS 受控比较与盲听
    def create_comparison(self, name: str, config: dict) -> str:
        cid = new_id("cmp")
        with self._conn() as c:
            c.execute("INSERT INTO tts_comparisons VALUES (?,?,?,?)",
                      (cid, name, json.dumps(config, ensure_ascii=False), now_iso()))
        return cid

    def add_tts_sample(self, comparison_id: str, *, item_idx: int, item_key: str, text: str, engine: str,
                       voice_id: str, director: str, script: Optional[SpeechScript], audio_path: Optional[str],
                       render: Optional[RenderInfo], metrics: Optional[dict] = None,
                       error: Optional[str] = None) -> str:
        sid = new_id("smp")
        with self._conn() as c:
            c.execute("INSERT INTO tts_samples VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                      (sid, comparison_id, item_idx, item_key, text, engine, voice_id, director, _dump(script),
                       audio_path, _dump(render), json.dumps(metrics or {}, ensure_ascii=False), error, now_iso()))
        return sid

    def update_sample_metrics(self, sample_id: str, metrics: dict) -> None:
        with self._conn() as c:
            c.execute("UPDATE tts_samples SET metrics = ? WHERE id = ?",
                      (json.dumps(metrics, ensure_ascii=False), sample_id))

    def list_comparisons(self) -> list[dict]:
        with self._conn() as c:
            rows = c.execute("SELECT c.*, (SELECT COUNT(*) FROM tts_samples s WHERE s.comparison_id = c.id) AS n, "
                             "(SELECT COUNT(*) FROM listen_ratings r JOIN tts_samples s ON r.sample_id = s.id "
                             "WHERE s.comparison_id = c.id) AS n_ratings FROM tts_comparisons c "
                             "ORDER BY c.created_at DESC").fetchall()
        return [{"id": r["id"], "name": r["name"], "config": json.loads(r["config"] or "{}"), "n_samples": r["n"],
                 "n_ratings": r["n_ratings"], "created_at": r["created_at"]} for r in rows]

    def get_comparison(self, comparison_id: str) -> dict:
        with self._conn() as c:
            r = c.execute("SELECT * FROM tts_comparisons WHERE id = ?", (comparison_id,)).fetchone()
            if r is None:
                raise NotFound(f"比较不存在：{comparison_id}")
            rows = c.execute("SELECT * FROM tts_samples WHERE comparison_id = ? ORDER BY item_idx, rowid",
                             (comparison_id,)).fetchall()
        samples = [{"id": x["id"], "item_idx": x["item_idx"], "item_key": x["item_key"], "text": x["text"],
                    "engine": x["engine"], "voice_id": x["voice_id"], "director": x["director"],
                    "script": json.loads(x["script"]) if x["script"] else None, "audio_path": x["audio_path"],
                    "render": json.loads(x["render"]) if x["render"] else None,
                    "metrics": json.loads(x["metrics"] or "{}"), "error": x["error"]} for x in rows]
        return {"id": r["id"], "name": r["name"], "config": json.loads(r["config"] or "{}"),
                "created_at": r["created_at"], "samples": samples}

    def add_listen_rating(self, sample_id: str, rater: str, scores: dict, best: bool = False, notes: str = "") -> str:
        rid = new_id("lr")
        with self._conn() as c:
            if c.execute("SELECT 1 FROM tts_samples WHERE id = ?", (sample_id,)).fetchone() is None:
                raise NotFound(f"样本不存在：{sample_id}")
            c.execute("INSERT INTO listen_ratings VALUES (?,?,?,?,?,?,?)",
                      (rid, sample_id, rater, json.dumps(scores), int(best), notes, now_iso()))
        return rid

    def listen_ratings(self, comparison_id: str) -> list[dict]:
        with self._conn() as c:
            rows = c.execute("SELECT r.*, s.engine, s.director, s.item_idx FROM listen_ratings r "
                             "JOIN tts_samples s ON r.sample_id = s.id WHERE s.comparison_id = ? "
                             "ORDER BY r.created_at", (comparison_id,)).fetchall()
        return [{"id": r["id"], "sample_id": r["sample_id"], "rater": r["rater"],
                 "scores": json.loads(r["scores"] or "{}"), "best": bool(r["best"]), "notes": r["notes"] or "",
                 "engine": r["engine"], "director": r["director"], "item_idx": r["item_idx"],
                 "created_at": r["created_at"]} for r in rows]
