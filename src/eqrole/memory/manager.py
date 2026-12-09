"""记忆管理：读路径（装配上下文）在对话主流程里同步执行；写路径在后台单线程里串行执行。

写路径：
1. 逐轮抽取：LLM 提议操作 → write_guard 校验 → 写入并记日志；
2. 段摘要：滑出最近窗口、还没摘要的轮次满 segment_turns 轮时生成；
3. 情节收尾：新的一次聊天开始时，给上一次聊天写情节摘要并做反思，然后衰减归档。
用户在界面上的编辑 / 删除 / 恢复 / 置顶也在这里，同样记日志。
"""

from __future__ import annotations

import logging
import threading
from concurrent.futures import Future, ThreadPoolExecutor, wait
from datetime import date, datetime, timedelta, timezone
from typing import Callable, Optional, TypeVar
from zoneinfo import ZoneInfo

import numpy as np

from ..config import Settings
from ..llm.client import LLMClient
from ..llm.routing import call_with_fallback
from ..schemas import MEMORY_KINDS, Instance, MemoryItem, Summary, Turn, now_iso
from ..store import Store, new_id
from .context import EVENT_ARCHIVE_DAYS, MemoryContext, MemoryReader, parse_ts, retention
from .embed import Embedder
from .extract import close_episode, date_text, extract_ops, summarize_segment
from .write_guard import Source, check_op

T = TypeVar("T")

log = logging.getLogger(__name__)
DEDUPE_SIM = 0.92
ARCHIVE_RETENTION = 0.05


def _pair(t: Turn) -> tuple[str, str]:
    v = t.selected_variant()
    return t.user_text, v.reply_text if v else ""


class MemoryManager:
    def __init__(self, settings: Settings, store: Store, llm_getter: Callable[[], LLMClient],
                 embedder_getter: Callable[[], Embedder]):
        self.settings, self.store = settings, store
        self._llm_getter, self._embedder_getter = llm_getter, embedder_getter
        self._executor = ThreadPoolExecutor(1, thread_name_prefix="memory") if settings.memory_async else None
        self._pending: list[Future] = []
        self._lock = threading.Lock()
        self.tz = ZoneInfo(settings.timezone)

    @property
    def reader(self) -> MemoryReader:
        return MemoryReader(self.settings, self.store, self._embedder_getter())

    def _call(self, inst: Instance, fn: Callable[[str], T]) -> T:
        """按实例的模型绑定调用记忆模型：选了 Gemini 时先用它，不可用则改用千问 MEMORY_MODEL（记日志）。"""
        return call_with_fallback(self.settings, inst.llm, "memory", fn)[0]

    # ------------------------------------------------------------ 任务调度
    def _run(self, fn, *args) -> None:
        try:
            fn(*args)
        except Exception:  # noqa: BLE001 - 记忆整理失败不影响对话
            log.exception("记忆整理失败：%s", getattr(fn, "__name__", fn))

    def _submit(self, fn, *args) -> None:
        if self._executor is None:
            self._run(fn, *args)
            return
        fut = self._executor.submit(self._run, fn, *args)
        with self._lock:
            self._pending = [f for f in self._pending if not f.done()] + [fut]

    def flush(self, timeout: Optional[float] = None) -> None:
        with self._lock:
            pending = list(self._pending)
        if pending:
            wait(pending, timeout=timeout)

    # ------------------------------------------------------------ 读路径
    def build_context(self, inst: Instance, turns: list[Turn], *, query: str, now: datetime, episode: int,
                      as_of_idx: Optional[int] = None) -> MemoryContext:
        return self.reader.build(inst, turns, query=query, now=now, episode=episode, as_of_idx=as_of_idx)

    def mark_used(self, ctx: MemoryContext) -> None:
        if ctx.trace:
            ids = [t.ref_id for t in ctx.trace.items if t.layer in ("L1", "L2")]
            self.store.mark_memories_used(ids, ctx.now.isoformat(timespec="seconds"))

    # ------------------------------------------------------------ 写路径：入口
    def seed(self, inst: Instance, intro: str) -> Optional[MemoryItem]:
        """创建实例时用户填写的初始信息：作为置顶记忆保存（不经过 LLM）。"""
        intro = (intro or "").strip()
        if not intro or inst.memory_mode == "window":
            return None
        return self.add_manual(inst.id, kind="profile", content=f"对方的自我介绍：{intro[:120]}", pinned=True)

    def after_turn(self, instance_id: str, turn_id: str) -> None:
        self._submit(self._process_turn, instance_id, turn_id)

    def on_new_episode(self, instance_id: str, prev_episode: int, now: Optional[datetime] = None) -> None:
        self._submit(self._close_episode, instance_id, prev_episode, now)

    def consolidate(self, instance_id: str) -> dict:
        """手动整理：等后台任务完成，补齐段摘要，收尾之前所有没收尾的聊天，再做衰减归档。"""
        self.flush()
        inst = self.store.get_instance(instance_id)
        if inst.memory_mode == "window":
            return {"segments": 0, "episodes": 0, "archived": 0}
        n_seg = self._maybe_segment(inst, min_turns=1)
        current = inst.turns[-1].episode if inst.turns else 0
        done = {s.episode for s in self.store.list_summaries(inst.id) if s.level == "episode"}
        n_ep = 0
        for ep in sorted({t.episode for t in inst.turns}):
            if ep < current and ep not in done:
                self._close_episode(inst.id, ep)
                n_ep += 1
        now = parse_ts(inst.turns[-1].created_at) if inst.turns else datetime.now(timezone.utc)
        return {"segments": n_seg, "episodes": n_ep, "archived": self.housekeeping(inst.id, now)}

    # ------------------------------------------------------------ 写路径：逐轮抽取
    def _embed(self, texts: list[str]) -> tuple[np.ndarray, str]:
        reader = self.reader
        vecs, emb = reader._embed_safe(texts)
        return vecs, emb.name

    def _similar(self, inst_id: str, text: str, k: int = 5) -> list[MemoryItem]:
        rows = self.store.list_memories(inst_id, ("active",), with_embeddings=True)
        if not rows:
            return []
        reader = self.reader
        vecs, emb = reader.ensure_vectors(rows, "memory")
        q = emb.embed([text])[0]
        scored = sorted(zip(rows, vecs), key=lambda x: -float(np.dot(q, x[1])) if x[1] is not None else 0)
        return [r[0] for r, _ in scored[:k]]

    def _process_turn(self, instance_id: str, turn_id: str) -> None:
        inst = self.store.get_instance(instance_id)
        if inst.memory_mode == "window":
            return
        turn = next((t for t in inst.turns if t.id == turn_id), None)
        if turn is None:
            return
        now = parse_ts(turn.created_at) or datetime.now(timezone.utc)
        prev = [t for t in inst.turns if t.idx < turn.idx][-2:]
        similar = self._similar(inst.id, turn.user_text)
        res = self._call(inst, lambda model: extract_ops(
            self._llm_getter(), role_name=inst.card.name, now_local=now.astimezone(self.tz),
            user_text=turn.user_text, context=[_pair(t) for t in prev], reply=_pair(turn)[1],
            similar=similar, model=model))
        sources = [Source(t.id, t.idx, t.user_text) for t in [turn, *prev]]
        self._apply_ops(inst, res.ops, sources=sources, current_text=turn.user_text, actor="extractor",
                        turn_id=turn.id, now=now)
        self._maybe_segment(self.store.get_instance(instance_id))

    def _apply_ops(self, inst: Instance, ops, *, sources: list[Source], current_text: str, actor: str,
                   turn_id: Optional[str], now: datetime) -> list[str]:
        existing = {m.id: m for m in self.store.list_memories(inst.id, ("active",))}
        ts = now.isoformat(timespec="seconds")
        changed = []
        for op in ops:
            chk = check_op(op, sources=sources, existing=existing, current_text=current_text)
            if not chk.ok:
                if chk.reason != "noop":
                    self.store.log_memory(inst.id, "rejected", actor, memory_id=op.target_id, turn_id=turn_id, ts=ts,
                                          detail={"op": op.op, "content": op.content, "reason": chk.reason})
                continue
            if op.op == "forget":
                self.store.update_memory(op.target_id, status="deleted", updated_at=ts)
                self.store.log_memory(inst.id, "forget", actor, memory_id=op.target_id, turn_id=turn_id, ts=ts,
                                      detail={"reason": "对方要求忘掉"})
                existing.pop(op.target_id, None)
                continue
            if op.op == "reinforce":
                changed.append(self._reinforce(existing[op.target_id], chk.sources, ts, actor, turn_id))
                continue
            vec, model = self._embed([chk.content])
            dup = self._find_duplicate(inst.id, chk.content, vec[0], model, exclude=op.target_id)
            if op.op == "add" and dup is not None:
                changed.append(self._reinforce(dup, chk.sources, ts, actor, turn_id))
                continue
            old = existing.get(op.target_id or "") if op.op == "supersede" else None
            src_ids = [s.turn_id for s in chk.sources]
            item = MemoryItem(
                id=new_id("m"), instance_id=inst.id, kind=op.kind, content=chk.content,
                evidence=[s.text[:60] for s in chk.sources] if actor == "reflection" else [op.evidence_quote[:60]],
                source_turn_ids=list(dict.fromkeys(src_ids + (old.source_turn_ids if old else []))),
                source_idx=min(s.idx for s in chk.sources), importance=chk.importance, confidence=chk.confidence,
                origin="inferred" if op.kind == "trait" else op.origin, sensitive=chk.sensitive,
                pinned=bool(old and old.pinned), supersedes=old.id if old else None, event_date=chk.event_date,
                created_at=ts, updated_at=ts)
            self.store.add_memory(item, vec[0], model)
            if old:
                self.store.update_memory(old.id, status="superseded", updated_at=ts)
                existing.pop(old.id, None)
            existing[item.id] = item
            self.store.log_memory(inst.id, op.op, actor, memory_id=item.id, turn_id=turn_id, ts=ts,
                                  detail={"content": item.content, "kind": item.kind, "supersedes": item.supersedes,
                                          "evidence": item.evidence})
            changed.append(item.id)
        return changed

    def _find_duplicate(self, inst_id: str, content: str, vec: np.ndarray, model: str,
                        exclude: Optional[str] = None) -> Optional[MemoryItem]:
        for m, v, mm in self.store.list_memories(inst_id, ("active",), with_embeddings=True):
            if m.id == exclude:
                continue
            if m.content == content or (v is not None and mm == model and v.shape == vec.shape
                                        and float(np.dot(v, vec)) >= DEDUPE_SIM):
                return m
        return None

    def _reinforce(self, m: MemoryItem, sources, ts: str, actor: str, turn_id: Optional[str]) -> str:
        ids = list(dict.fromkeys(m.source_turn_ids + [s.turn_id for s in sources]))
        evidence = list(dict.fromkeys(m.evidence + [s.text[:60] for s in sources]))[-5:]
        cap = 0.85 if m.kind == "trait" and len(set(ids)) >= 2 else (0.7 if m.kind == "trait" else 0.95)
        conf = min(cap, m.confidence + 0.1)
        self.store.update_memory(m.id, source_turn_ids=ids, evidence=evidence, confidence=conf, updated_at=ts)
        self.store.log_memory(m.instance_id, "reinforce", actor, memory_id=m.id, turn_id=turn_id, ts=ts,
                              detail={"content": m.content, "confidence": round(conf, 2)})
        return m.id

    # ------------------------------------------------------------ 写路径：段摘要
    def _maybe_segment(self, inst: Instance, min_turns: Optional[int] = None) -> int:
        if inst.memory_mode == "window" or not inst.turns:
            return 0
        need = min_turns or self.settings.segment_turns
        window_start = max(0, len(inst.turns) - self.settings.recent_turns)
        summaries = self.store.list_summaries(inst.id)
        covered = max((s.turn_to for s in summaries if s.level == "segment"), default=-1)
        pending = [t for t in inst.turns if covered < t.idx < window_start]
        made = 0
        while pending:
            ep = pending[0].episode
            chunk = [t for t in pending if t.episode == ep][:self.settings.segment_turns]
            ends_episode = len(chunk) < self.settings.segment_turns and any(t.episode != ep for t in pending)
            if len(chunk) < need and not ends_episode:
                break
            prev = [s for s in self.store.list_summaries(inst.id) if s.level == "segment"]
            text = self._call(inst, lambda model: summarize_segment(
                self._llm_getter(), role_name=inst.card.name, turns=[_pair(t) for t in chunk],
                previous=prev[-1].content if prev else None, model=model))
            if text:
                vec, model = self._embed([text])
                sm = Summary(id=new_id("sm"), instance_id=inst.id, level="segment", episode=ep,
                             turn_from=chunk[0].idx, turn_to=chunk[-1].idx, content=text[:200],
                             created_at=chunk[-1].created_at)
                self.store.add_summary(sm, vec[0], model)
                self.store.log_memory(inst.id, "summary", "summarizer", memory_id=sm.id, ts=sm.created_at,
                                      detail={"level": "segment", "turns": [sm.turn_from, sm.turn_to],
                                              "content": sm.content})
                made += 1
            pending = pending[len(chunk):]
        return made

    # ------------------------------------------------------------ 写路径：情节收尾 + 反思 + 衰减
    def _close_episode(self, instance_id: str, episode: int, now: Optional[datetime] = None) -> None:
        inst = self.store.get_instance(instance_id)
        if inst.memory_mode == "window":
            return
        summaries = self.store.list_summaries(inst.id)
        if any(s.level == "episode" and s.episode == episode for s in summaries):
            return
        turns = [t for t in inst.turns if t.episode == episode]
        if not turns:
            return
        segs = [s for s in summaries if s.level == "segment" and s.episode == episode]
        covered = max((s.turn_to for s in segs), default=-1)
        tail = [t for t in turns if t.idx > covered][-12:]
        end = parse_ts(turns[-1].created_at) or datetime.now(timezone.utc)
        traits = [m for m in self.store.list_memories(inst.id, ("active",)) if m.kind in ("trait", "preference")]
        res = self._call(inst, lambda model: close_episode(
            self._llm_getter(), role_name=inst.card.name, date=date_text(end.astimezone(self.tz)),
            turns=[_pair(t) for t in tail], segments=[s.content for s in segs], memories=traits, model=model))
        if res.summary.strip():
            vec, model = self._embed([res.summary])
            sm = Summary(id=new_id("sm"), instance_id=inst.id, level="episode", episode=episode,
                         turn_from=turns[0].idx, turn_to=turns[-1].idx, content=res.summary.strip()[:240],
                         created_at=turns[-1].created_at)
            self.store.add_summary(sm, vec[0], model)
            self.store.log_memory(inst.id, "summary", "reflection", memory_id=sm.id, ts=sm.created_at,
                                  detail={"level": "episode", "episode": episode, "content": sm.content})
        sources = [Source(t.id, t.idx, t.user_text) for t in turns]
        ops = [op for op in res.ops if op.op in ("add", "reinforce") and op.kind in (None, "trait", "preference")]
        self._apply_ops(inst, ops, sources=sources, current_text="", actor="reflection", turn_id=None, now=end)
        self.housekeeping(inst.id, now or end)

    def housekeeping(self, instance_id: str, now: datetime) -> int:
        """衰减归档：过期事件、保持度很低且不重要的条目标为 archived（不删除，界面上可以恢复）。"""
        today = now.astimezone(self.tz).date()
        ts = now.isoformat(timespec="seconds")
        n = 0
        for m in self.store.list_memories(instance_id, ("active",)):
            if m.pinned or m.user_edited:
                continue
            reason = None
            if m.kind == "event" and m.event_date and date.fromisoformat(m.event_date) < today - timedelta(
                    EVENT_ARCHIVE_DAYS):
                reason = "事件已过去"
            elif m.importance <= 2 and retention(m, now) < ARCHIVE_RETENTION:
                reason = "长时间没有用到"
            if reason:
                self.store.update_memory(m.id, status="archived", updated_at=ts)
                self.store.log_memory(instance_id, "archive", "decay", memory_id=m.id, ts=ts,
                                      detail={"content": m.content, "reason": reason})
                n += 1
        return n

    # ------------------------------------------------------------ 用户控制（界面）
    def add_manual(self, instance_id: str, *, kind: str, content: str, pinned: bool = False,
                   importance: int = 4) -> MemoryItem:
        if kind not in MEMORY_KINDS:
            raise ValueError(f"未知记忆类型：{kind}")
        content = content.strip()
        if not content:
            raise ValueError("记忆内容不能为空")
        vec, model = self._embed([content])
        item = MemoryItem(id=new_id("m"), instance_id=instance_id, kind=kind, content=content[:120], origin="user",
                          pinned=pinned, importance=importance, confidence=1.0, user_edited=True)
        self.store.add_memory(item, vec[0], model)
        self.store.log_memory(instance_id, "add", "user", memory_id=item.id, detail={"content": item.content})
        return item

    def edit(self, memory_id: str, **fields) -> MemoryItem:
        m = self.store.get_memory(memory_id)
        allowed = {k: v for k, v in fields.items()
                   if k in ("content", "pinned", "importance", "status", "kind", "event_date") and v is not None}
        if "status" in allowed and allowed["status"] not in ("active", "archived", "deleted"):
            raise ValueError("状态只能是 active / archived / deleted")
        if "kind" in allowed and allowed["kind"] not in MEMORY_KINDS:
            raise ValueError("未知记忆类型")
        if "importance" in allowed:
            allowed["importance"] = max(1, min(5, int(allowed["importance"])))
        emb = {}
        if "content" in allowed:
            allowed["content"] = str(allowed["content"]).strip()[:120]
            if not allowed["content"]:
                raise ValueError("记忆内容不能为空")
            vec, model = self._embed([allowed["content"]])
            emb = {"embedding": vec[0], "embed_model": model}
        item = self.store.update_memory(memory_id, user_edited=True, **allowed, **emb)
        op = {"deleted": "delete", "active": "restore", "archived": "archive"}.get(allowed.get("status", ""), "edit")
        self.store.log_memory(m.instance_id, op, "user", memory_id=memory_id,
                              detail={k: v for k, v in allowed.items()})
        return item

    def view(self, instance_id: str) -> dict:
        self.store.get_instance(instance_id, with_turns=False)
        items = self.store.list_memories(instance_id, statuses=None)
        groups: dict[str, list] = {k: [] for k in MEMORY_KINDS}
        archived, deleted = [], []
        for m in items:
            d = m.model_dump()
            d["l1"] = m.pinned or m.kind in ("profile", "preference") or (
                m.kind == "trait" and len(set(m.source_turn_ids)) >= 2 and m.confidence >= 0.6)
            if m.status == "active":
                groups[m.kind].append(d)
            elif m.status == "archived":
                archived.append(d)
            elif m.status == "deleted":
                deleted.append(d)
        summaries = [s.model_dump() for s in self.store.list_summaries(instance_id)]
        return {"groups": groups, "archived": archived, "deleted": deleted, "summaries": summaries,
                "kinds": MEMORY_KINDS, "updated_at": now_iso()}

