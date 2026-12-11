"""记忆抽取、段摘要、情节收尾与反思（LLM 调用部分）。

LLM 只“提议”操作，是否写入由 write_guard 的确定性校验决定。
"""

from __future__ import annotations

import secrets
from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, field_validator

from ..llm.client import LLMClient, chat_model
from ..llm.prompts import render
from ..schemas import MEMORY_KINDS, MemoryItem

WEEKDAYS = "一二三四五六日"


class MemoryOp(BaseModel):
    op: Literal["add", "supersede", "reinforce", "forget", "noop"] = "noop"
    target_id: Optional[str] = None
    kind: Optional[str] = None
    content: str = ""
    evidence_quote: str = ""
    evidence_quotes: list[str] = []  # 反思时可以给多条出处
    importance: int = 3
    confidence: float = 0.8
    origin: Literal["stated", "inferred"] = "stated"
    sensitive: bool = False
    event_date: Optional[str] = None

    @field_validator("kind")
    @classmethod
    def _kind(cls, v: Optional[str]) -> Optional[str]:
        return v if v in MEMORY_KINDS else None

    @field_validator("importance", mode="before")
    @classmethod
    def _imp(cls, v) -> int:
        try:
            return max(1, min(5, int(v)))
        except (TypeError, ValueError):
            return 3

    @field_validator("confidence", mode="before")
    @classmethod
    def _conf(cls, v) -> float:
        try:
            return max(0.0, min(1.0, float(v)))
        except (TypeError, ValueError):
            return 0.5


class ExtractResult(BaseModel):
    ops: list[MemoryOp] = []


class SegmentSummary(BaseModel):
    summary: str


class EpisodeResult(BaseModel):
    summary: str
    ops: list[MemoryOp] = []


def boundary() -> str:
    return f"data-{secrets.token_hex(4)}"


def date_text(now_local: datetime) -> str:
    return f"{now_local:%Y-%m-%d}（星期{WEEKDAYS[now_local.weekday()]}）"


def memory_lines(items: list[MemoryItem]) -> list[str]:
    out = []
    for m in items:
        extra = f"，{m.event_date}" if m.event_date else ""
        tag = "推测" if m.origin == "inferred" else MEMORY_KINDS.get(m.kind, m.kind)
        out.append(f"[{m.id}]（{tag}{extra}）{m.content}")
    return out


def extract_ops(llm: LLMClient, *, role_name: str, now_local: datetime, user_text: str,
                context: list[tuple[str, str]], reply: str, similar: list[MemoryItem],
                model: Optional[str] = None) -> ExtractResult:
    b = boundary()
    system = render("memory_extract.md", role_name=role_name, today=date_text(now_local))
    user = render("memory_extract_user.md", role_name=role_name, boundary=b, memories=memory_lines(similar),
                  context=context, user_text=user_text.replace(b, ""), reply=reply)
    return chat_model(llm, [{"role": "system", "content": system}, {"role": "user", "content": user}],
                      ExtractResult, model=model, temperature=0.1, strict_output=True)


def summarize_segment(llm: LLMClient, *, role_name: str, turns: list[tuple[str, str]],
                      previous: Optional[str], model: Optional[str] = None) -> str:
    b = boundary()
    system = render("memory_summarize.md", role_name=role_name)
    user = render("memory_summarize_user.md", role_name=role_name, boundary=b, turns=turns, previous=previous)
    return chat_model(llm, [{"role": "system", "content": system}, {"role": "user", "content": user}],
                      SegmentSummary, model=model, temperature=0.2, strict_output=True).summary.strip()


def close_episode(llm: LLMClient, *, role_name: str, date: str, turns: list[tuple[str, str]],
                  segments: list[str], memories: list[MemoryItem], model: Optional[str] = None) -> EpisodeResult:
    b = boundary()
    system = render("memory_episode.md", role_name=role_name)
    user = render("memory_episode_user.md", role_name=role_name, boundary=b, date=date, turns=turns,
                  segments=segments, memories=memory_lines(memories))
    return chat_model(llm, [{"role": "system", "content": system}, {"role": "user", "content": user}],
                      EpisodeResult, model=model, temperature=0.2, strict_output=True)
