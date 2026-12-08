"""读路径：检索打分 + 分层装配（每层有预算），并记录本轮载入了什么（MemoryTrace）。

检索打分沿用 Generative Agents 的三项加权（相关性 / 重要度 / 时近性），时近性按 MemoryBank 的
艾宾浩斯式保持度 R = e^(−Δt/S) 计算，被用到的记忆会被强化（S 随使用次数增大）。
"""

from __future__ import annotations

import logging
import math
import secrets
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Optional
from zoneinfo import ZoneInfo

import numpy as np

from ..config import Settings
from ..schemas import MEMORY_KINDS, Instance, MemoryItem, MemoryTrace, Summary, TraceItem, Turn
from ..store import Store
from .embed import Embedder, HashEmbedder

log = logging.getLogger(__name__)

W_REL, W_IMP, W_RET = 0.5, 0.2, 0.3
S_KIND_DAYS = {"profile": 3650, "preference": 365, "trait": 180, "relationship": 90, "commitment": 30, "event": 14}
MIN_SCORE = 0.3
EVENT_PAST_DAYS, EVENT_AHEAD_DAYS = 1, 3  # 这个窗口内的事件一定载入（主动关心）
EVENT_ARCHIVE_DAYS = 3
SUMMARY_MIN_REL = 0.3
YOUNG_EPISODE_TURNS = 3
WEEKDAYS = "一二三四五六日"


def parse_ts(s: Optional[str]) -> Optional[datetime]:
    if not s:
        return None
    dt = datetime.fromisoformat(s)
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def retention(m: MemoryItem, now: datetime) -> float:
    ref = parse_ts(m.last_used_at) or parse_ts(m.updated_at) or parse_ts(m.created_at) or now
    days = max(0.0, (now - ref).total_seconds() / 86400)
    strength = S_KIND_DAYS.get(m.kind, 60) * (1 + 0.5 * m.use_count)
    return math.exp(-days / strength)


def trait_eligible(m: MemoryItem) -> bool:
    """性格推测进入常驻画像需要至少两轮不同的依据。"""
    return m.kind == "trait" and len(set(m.source_turn_ids)) >= 2 and m.confidence >= 0.6


def humanize_gap(delta: timedelta) -> str:
    s = delta.total_seconds()
    if s < 3600:
        return f"{max(1, int(s // 60))} 分钟"
    if s < 86400:
        return f"{int(s // 3600)} 小时"
    return f"{int(s // 86400)} 天"


def event_phrase(d: date, today: date) -> str:
    n = (d - today).days
    rel = {0: "今天", 1: "明天", 2: "后天", -1: "昨天", -2: "前天"}.get(n)
    if rel is None:
        rel = f"{n} 天后" if n > 0 else f"{-n} 天前"
    return f"{d.month}月{d.day}日，{rel}"


def item_line(m: MemoryItem, today: date) -> str:
    if m.origin == "inferred" or m.kind == "trait":
        tag = f"推测·{m.confidence:.1f}"
    elif m.kind == "event" and m.event_date:
        tag = "事件·" + event_phrase(date.fromisoformat(m.event_date), today)
    else:
        tag = MEMORY_KINDS.get(m.kind, m.kind)
    text = f"[{tag}] {m.content}"
    if m.sensitive:
        text += "（敏感：除非对方先提起，不要主动说出口）"
    return text


@dataclass
class MemoryContext:
    mode: str
    recent: list[tuple[str, str]]
    now: datetime
    now_text: str = ""
    gap_note: str = ""
    boundary: str = ""
    profile_lines: list[str] = field(default_factory=list)
    item_lines: list[str] = field(default_factory=list)
    summary_lines: list[str] = field(default_factory=list)
    trace: Optional[MemoryTrace] = None

    @property
    def has_memory(self) -> bool:
        return bool(self.profile_lines or self.item_lines or self.summary_lines)


def _cos(q: Optional[np.ndarray], v: Optional[np.ndarray]) -> float:
    if q is None or v is None or q.shape != v.shape:
        return 0.0
    return float(max(0.0, np.dot(q, v)))


class MemoryReader:
    def __init__(self, settings: Settings, store: Store, embedder: Embedder):
        self.settings, self.store, self.embedder = settings, store, embedder
        self.tz = ZoneInfo(settings.timezone)

    # ------------------------------------------------------------ 向量
    def _embed_safe(self, texts: list[str]) -> tuple[np.ndarray, Embedder]:
        try:
            return self.embedder.embed(texts), self.embedder
        except Exception as e:  # noqa: BLE001
            log.warning("embedding 失败，本次改用字符二元组向量：%s", e)
            fb = HashEmbedder()
            return fb.embed(texts), fb

    def ensure_vectors(self, rows: list[tuple], kind: str) -> tuple[list[Optional[np.ndarray]], Embedder]:
        """rows: [(item, vec, embed_model)]。向量缺失或模型不一致的条目重算并写回。"""
        stale = [i for i, (_, vec, model) in enumerate(rows) if vec is None or model != self.embedder.name]
        vecs = [r[1] for r in rows]
        emb = self.embedder
        if stale:
            texts = [rows[i][0].content for i in stale]
            new, emb = self._embed_safe(texts)
            if emb is not self.embedder:  # 退回了哈希向量：全部用哈希向量，且不写回
                all_new = emb.embed([r[0].content for r in rows])
                return list(all_new), emb
            for j, i in enumerate(stale):
                vecs[i] = new[j]
                if kind == "memory":
                    self.store.update_memory(rows[i][0].id, embedding=new[j], embed_model=emb.name,
                                             updated_at=rows[i][0].updated_at)
                else:
                    self.store.update_summary_embedding(rows[i][0].id, new[j], emb.name)
        return vecs, emb

    def embed_one(self, text: str) -> tuple[np.ndarray, str]:
        vec, emb = self._embed_safe([text])
        return vec[0], emb.name

    # ------------------------------------------------------------ 装配
    def build(self, inst: Instance, turns: list[Turn], *, query: str, now: datetime, episode: int,
              as_of_idx: Optional[int] = None) -> MemoryContext:
        s = self.settings
        as_of = len(turns) if as_of_idx is None else as_of_idx
        prior = [t for t in turns if t.idx < as_of]

        def pair(t: Turn) -> tuple[str, str]:
            v = t.selected_variant()
            return t.user_text, v.reply_text if v else ""

        if inst.memory_mode == "window":
            recent = [pair(t) for t in prior[-s.history_turns:]]
            return MemoryContext(mode="window", recent=recent, now=now,
                                 trace=MemoryTrace(mode="window", recent_turns=len(recent), episode=episode))

        # L4 最近原文（预算内尽量多，至少 1 轮）
        window = prior[-s.recent_turns:]
        while len(window) > 1 and sum(len(a) + len(b) for a, b in map(pair, window)) > s.budget_recent_chars:
            window = window[1:]
        recent = [pair(t) for t in window]
        window_start = window[0].idx if window else as_of

        local = now.astimezone(self.tz)
        today = local.date()
        ctx = MemoryContext(mode="layered", recent=recent, now=now, boundary=f"data-{secrets.token_hex(4)}",
                            now_text=f"{local.month}月{local.day}日 星期{WEEKDAYS[local.weekday()]} {local:%H:%M}")
        trace = MemoryTrace(mode="layered", recent_turns=len(recent), episode=episode)
        if prior and episode > prior[-1].episode:
            last = parse_ts(prior[-1].created_at)
            if last:
                ll = last.astimezone(self.tz)
                ctx.gap_note = (f"距离上次聊天已经过去 {humanize_gap(now - last)}（上次是 {ll.month}月{ll.day}日），"
                                f"这是新的一次聊天。")
                trace.gap_note = ctx.gap_note
        ep_turns = sum(1 for t in prior if t.episode == episode)

        rows = [r for r in self.store.list_memories(inst.id, ("active",), with_embeddings=True)
                if r[0].source_idx < as_of]
        rows = [r for r in rows if not (r[0].kind == "event" and r[0].event_date and
                                        date.fromisoformat(r[0].event_date) < today - timedelta(EVENT_ARCHIVE_DAYS))]
        qvec = None
        if rows:
            vecs, emb = self.ensure_vectors(rows, "memory")
            qvec = emb.embed([query])[0] if emb is not self.embedder else self.embed_one(query)[0]
        else:
            vecs = []

        # L1 用户画像（常驻）
        used: set[str] = set()
        l1 = [r for r in rows if r[0].pinned or r[0].kind in ("profile", "preference") or trait_eligible(r[0])]
        l1.sort(key=lambda r: (not r[0].pinned, -r[0].importance, r[0].created_at))
        chars = 0
        for m, _, _ in l1:
            line = item_line(m, today)
            if chars + len(line) > s.budget_profile_chars:
                continue
            chars += len(line)
            ctx.profile_lines.append(line)
            used.add(m.id)
            trace.items.append(TraceItem(layer="L1", ref_id=m.id, kind=m.kind, text=m.content,
                                         reason="pinned" if m.pinned else "profile"))
        trace.chars["L1"] = chars

        # L2 长期条目（临近事件强制 + 打分检索）
        forced, scored = [], []
        for (m, _, _), vec in zip(rows, vecs):
            if m.id in used:
                continue
            if m.kind == "event" and m.event_date:
                n = (date.fromisoformat(m.event_date) - today).days
                if -EVENT_PAST_DAYS <= n <= EVENT_AHEAD_DAYS:
                    forced.append((m, 1.0, "upcoming_event"))
                    continue
            rel = _cos(qvec, vec)
            score = W_REL * rel + W_IMP * m.importance / 5 + W_RET * retention(m, now)
            if score >= MIN_SCORE:
                scored.append((m, round(score, 3), "score"))
        scored.sort(key=lambda x: -x[1])
        chars, n = 0, 0
        for m, score, reason in [*forced, *scored]:
            line = item_line(m, today)
            if n >= s.budget_items_max or chars + len(line) > s.budget_items_chars:
                continue
            chars += len(line)
            n += 1
            ctx.item_lines.append(line)
            trace.items.append(TraceItem(layer="L2", ref_id=m.id, kind=m.kind, text=m.content, score=score,
                                         reason=reason))
        trace.chars["L2"] = chars

        # L3 摘要
        srows = [r for r in self.store.list_summaries(inst.id, with_embeddings=True) if r[0].turn_to < as_of]
        picks: list[tuple[Summary, str]] = []
        segs_now = [r[0] for r in srows if r[0].level == "segment" and r[0].episode == episode
                    and r[0].turn_to < window_start]
        if segs_now:
            picks.append((segs_now[-1], "earlier_this_episode"))
        if ep_turns < YOUNG_EPISODE_TURNS and episode > 0:
            prev_ep = [r[0] for r in srows if r[0].level == "episode" and r[0].episode == episode - 1]
            prev_seg = [r[0] for r in srows if r[0].level == "segment" and r[0].episode == episode - 1]
            if prev_ep:
                picks.append((prev_ep[-1], "last_episode"))
            elif prev_seg:
                picks.append((prev_seg[-1], "last_episode"))
        chosen = {p[0].id for p in picks}
        rest = [r for r in srows if r[0].id not in chosen and r[0].turn_to < window_start]
        if rest:
            svecs, semb = self.ensure_vectors(rest, "summary")
            sq = qvec if (qvec is not None and semb is self.embedder) else semb.embed([query])[0]
            best = max(zip(rest, svecs), key=lambda x: _cos(sq, x[1]))
            if _cos(sq, best[1]) >= SUMMARY_MIN_REL:
                picks.append((best[0][0], "relevant"))
        chars = 0
        label = {"earlier_this_episode": "这次聊天较早的部分", "last_episode": "上次聊天", "relevant": "以前聊过"}
        for sm, reason in picks:
            d = (parse_ts(sm.created_at) or now).astimezone(self.tz)
            line = f"[{label[reason]}·{d.month}月{d.day}日] {sm.content}"
            if chars + len(line) > s.budget_summary_chars:
                continue
            chars += len(line)
            ctx.summary_lines.append(line)
            trace.items.append(TraceItem(layer="L3", ref_id=sm.id, kind=sm.level, text=sm.content, reason=reason))
        trace.chars["L3"] = chars
        trace.chars["L4"] = sum(len(a) + len(b) for a, b in recent)
        ctx.trace = trace
        return ctx
