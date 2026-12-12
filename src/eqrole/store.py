"""SQLite 持久化角色、情境、语音对话和记忆。

结构化字段以 JSON 存储；记忆向量以 float32 BLOB 存储。对话相关的表都通过外键挂在 instances 上，
删除实例时级联删除。库结构版本记在 PRAGMA user_version；v3、v4 在原库中升级（v3 先备份），已有对话继续使用。
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
import uuid
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

import numpy as np

from .schemas import (GuardReport, Instance, LLMBinding, MemoryItem, MemoryTrace, Overrides, PartAudio, Perception,
                      RenderInfo, ReplyPart, RoleCard, Scenario, SpeechScript, StrategyPlan, Summary, TTSBinding, Turn,
                      Variant, VoiceEvidence, now_iso)

log = logging.getLogger(__name__)
SCHEMA_VERSION = 6

SCHEMA = """
CREATE TABLE IF NOT EXISTS custom_roles (
    id TEXT PRIMARY KEY, card TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS custom_scenarios (
    id TEXT PRIMARY KEY, scenario TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS instances (
    id TEXT PRIMARY KEY, card_id TEXT NOT NULL, card TEXT NOT NULL, label TEXT NOT NULL, tts TEXT NOT NULL,
    memory_mode TEXT NOT NULL, scenario_id TEXT, tags TEXT, canary TEXT,
    created_at TEXT NOT NULL, last_active_at TEXT, llm TEXT
);
CREATE TABLE IF NOT EXISTS turns (
    id TEXT PRIMARY KEY, instance_id TEXT NOT NULL REFERENCES instances(id) ON DELETE CASCADE,
    idx INTEGER NOT NULL, episode INTEGER NOT NULL DEFAULT 0, user_text TEXT NOT NULL, user_audio TEXT,
    voice_evidence TEXT, perception TEXT, selected_variant_id TEXT, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS variants (
    id TEXT PRIMARY KEY, turn_id TEXT NOT NULL REFERENCES turns(id) ON DELETE CASCADE,
    plan TEXT, reply_text TEXT NOT NULL, note TEXT, audio_path TEXT, speech_script TEXT,
    render TEXT, overrides TEXT, latency TEXT, memory_trace TEXT, guard TEXT, created_at TEXT NOT NULL,
    models TEXT, parts TEXT, audio_parts TEXT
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
CREATE INDEX IF NOT EXISTS idx_turns_instance ON turns(instance_id, idx);
CREATE INDEX IF NOT EXISTS idx_variants_turn ON variants(turn_id);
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


def _dump_parts_audio(items: list) -> Optional[str]:
    if not items:
        return None
    return json.dumps([a.model_dump() if a else None for a in items], ensure_ascii=False)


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
        """升级 v3、v4 数据；更早的不兼容结构保留原库备份。"""
        if not self.db_path.exists():
            return
        conn = sqlite3.connect(self.db_path)
        try:
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            has_tables = conn.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='table'").fetchone()[0]
        finally:
            conn.close()
        if version == 3:
            # 保留旧库快照，在原库中升级，已有实例、对话与音频路径继续有效。
            with closing(sqlite3.connect(self.db_path, timeout=30)) as conn, conn:
                conn.execute("BEGIN IMMEDIATE")
                if conn.execute("PRAGMA user_version").fetchone()[0] == 3:  # 另一进程可能已经升级
                    backup = self.db_path.with_name(f"{self.db_path.name}.bak-v3-{time.time_ns()}")
                    with closing(sqlite3.connect(self.db_path)) as source, closing(sqlite3.connect(backup)) as dest:
                        source.backup(dest)
                    for table in ("listen_ratings", "tts_samples", "tts_comparisons", "ratings"):
                        conn.execute(f"DROP TABLE IF EXISTS {table}")
                    for table in ("instances", "variants"):
                        conn.execute(f"ALTER TABLE {table} DROP COLUMN mode")
                    conn.execute("PRAGMA user_version = 4")
            version = 4
        if version == 4:
            # v5：实例的模型绑定（各环节千问 / Gemini）和每个版本实际使用的模型。只加可空列（幂等），无需备份。
            with closing(sqlite3.connect(self.db_path, timeout=30)) as conn, conn:
                conn.execute("BEGIN IMMEDIATE")
                for table, column in (("instances", "llm"), ("variants", "models")):
                    if column not in {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}:
                        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} TEXT")
                conn.execute("PRAGMA user_version = 5")
            version = 5
        if version == 5:
            # v6：多条回复（每条一个对话框）及每条单独合成的音频。同样只加可空列。
            with closing(sqlite3.connect(self.db_path, timeout=30)) as conn, conn:
                conn.execute("BEGIN IMMEDIATE")
                for column in ("parts", "audio_parts"):
                    if column not in {r[1] for r in conn.execute("PRAGMA table_info(variants)")}:
                        conn.execute(f"ALTER TABLE variants ADD COLUMN {column} TEXT")
                conn.execute("PRAGMA user_version = 6")
            return
        if has_tables and version < 3:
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

    def create_custom_role(self, draft: RoleCard) -> RoleCard:
        card, _ = self.save_materials(draft, None)
        return card

    def save_materials(self, role: Optional[RoleCard], scenario: Optional[Scenario]):
        card = role.model_copy(update={"id": new_id("custom")}) if role else None
        if scenario:
            scenario = scenario.model_copy(update={"id": new_id("sc")})
        with self._conn() as c:
            if card:
                c.execute("INSERT INTO custom_roles VALUES (?, ?)", (card.id, card.model_dump_json()))
            if scenario:
                c.execute("INSERT INTO custom_scenarios VALUES (?, ?)", (scenario.id, scenario.model_dump_json()))
        return card, scenario

    def custom_scenarios(self) -> dict[str, Scenario]:
        with self._conn() as c:
            return {r["id"]: Scenario.model_validate_json(r["scenario"]) for r in
                    c.execute("SELECT id, scenario FROM custom_scenarios ORDER BY rowid")}

    def custom_roles(self) -> list[RoleCard]:
        with self._conn() as c:
            return [RoleCard.model_validate_json(row["card"]) for row in
                    c.execute("SELECT card FROM custom_roles ORDER BY rowid")]

    def custom_role(self, role_id: str) -> RoleCard:
        with self._conn() as c:
            row = c.execute("SELECT card FROM custom_roles WHERE id=?", (role_id,)).fetchone()
        if row is None:
            raise NotFound(f"未知角色：{role_id}")
        return RoleCard.model_validate_json(row["card"])

    # ------------------------------------------------------------ instances
    def create_instance(self, inst: Instance) -> Instance:
        with self._conn() as c:
            c.execute("INSERT INTO instances VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                      (inst.id, inst.card_id, inst.card.model_dump_json(), inst.label, inst.tts.model_dump_json(),
                       inst.memory_mode, inst.scenario_id, json.dumps(inst.tags, ensure_ascii=False),
                       inst.canary, inst.created_at, inst.last_active_at, inst.llm.model_dump_json()))
        return inst

    def _instance_from_row(self, r: sqlite3.Row) -> Instance:
        binding = TTSBinding.model_validate_json(r["tts"])
        if binding.engine == "qwen_cloud_audio_flash":
            binding.engine = "qwen_cloud_plus"
            if binding.voice_id not in {"longanlingxin_v3.1", "longanhuan_v3.1", "xunanchuan_v3.1"}:
                binding.voice_id = "longanlingxin_v3.1"
        return Instance(id=r["id"], card_id=r["card_id"], card=RoleCard.model_validate_json(r["card"]),
                        label=r["label"], tts=binding,
                        memory_mode=r["memory_mode"], scenario_id=r["scenario_id"],
                        tags=json.loads(r["tags"] or "[]"), canary=r["canary"] or "", created_at=r["created_at"],
                        last_active_at=r["last_active_at"], llm=_load(LLMBinding, r["llm"]) or LLMBinding())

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
            for (raw,) in c.execute("SELECT v.audio_parts FROM variants v JOIN turns t ON v.turn_id = t.id "
                                    "WHERE t.instance_id = ? AND v.audio_parts IS NOT NULL", (instance_id,)):
                files += [a["audio_path"] for a in json.loads(raw) if a and a.get("audio_path")]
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
        return Variant(id=r["id"], turn_id=r["turn_id"], plan=_load(StrategyPlan, r["plan"]),
                       reply_text=r["reply_text"], note=r["note"], audio_path=r["audio_path"],
                       speech_script=_load(SpeechScript, r["speech_script"]), render=_load(RenderInfo, r["render"]),
                       overrides=_load(Overrides, r["overrides"]),
                       latency_ms=json.loads(r["latency"] or "{}"),
                       memory_trace=_load(MemoryTrace, r["memory_trace"]), guard=_load(GuardReport, r["guard"]),
                       created_at=r["created_at"], models=json.loads(r["models"] or "{}"),
                       parts=[ReplyPart.model_validate(p) for p in json.loads(r["parts"])] if r["parts"] else None,
                       audio_parts=[PartAudio.model_validate(a) if a else None
                                    for a in json.loads(r["audio_parts"] or "[]")])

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
            c.execute("INSERT INTO variants VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                      (v.id, v.turn_id, _dump(v.plan), v.reply_text, v.note, v.audio_path,
                       _dump(v.speech_script), _dump(v.render), _dump(v.overrides), json.dumps(v.latency_ms),
                       _dump(v.memory_trace), _dump(v.guard), v.created_at, json.dumps(v.models),
                       json.dumps([p.model_dump() for p in v.parts], ensure_ascii=False) if v.parts else None,
                       _dump_parts_audio(v.audio_parts)))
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

    def update_variant_part_audio(self, variant_id: str, index: int, audio: PartAudio, script: SpeechScript,
                                  n_parts: int, *, reset: bool = False) -> list[Optional[PartAudio]]:
        """写入第 index 条消息的音频。reset=True（脚本被用户改过）时清掉其他各条的旧音频。"""
        with self._conn() as c:
            r = c.execute("SELECT audio_parts FROM variants WHERE id = ?", (variant_id,)).fetchone()
            if r is None:
                raise NotFound(f"版本不存在：{variant_id}")
            current = [] if reset else [PartAudio.model_validate(a) if a else None
                                        for a in json.loads(r["audio_parts"] or "[]")]
            current = (current + [None] * n_parts)[:max(n_parts, index + 1)]
            current[index] = audio
            c.execute("UPDATE variants SET audio_parts = ?, speech_script = ? WHERE id = ?",
                      (_dump_parts_audio(current), _dump(script), variant_id))
        return current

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
