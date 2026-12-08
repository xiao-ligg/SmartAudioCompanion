"""回复生成：策略模式（按规划生成）与直接模式（单一角色提示，对照组），以及输出防护的重写 / 兜底流程。

两种模式输出同一种结构 {"say": 要读出来的话, "note": 只在屏幕上显示的补充}，并经过同一套输出防护，
保证 A/B 对比只差“策略规划”这一个变量。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Optional

from pydantic import BaseModel, field_validator

from ..cards import Catalog
from ..guard.output_guard import (check_output, choose_fallback, fallback_category, finalize_note,
                                  rewrite_feedback, worst)
from ..guard.speakable import make_speakable
from ..llm.client import ContentBlocked, LLMClient, chat_model
from ..llm.prompts import history_messages, render
from ..schemas import GuardReport, InputVerdict, OutputIssue, RoleCard, StrategyPlan

SOFT_KINDS = {"too_long", "unspeakable", "format"}  # 最后一次仍有这些问题时直接截断 / 接受，不兜底
MAX_CHARS = {"short": 100, "medium": 170, "direct": 140}


class ReplyOut(BaseModel):
    say: str
    note: Optional[str] = None

    @field_validator("note", mode="before")
    @classmethod
    def _note(cls, v):
        if isinstance(v, list):
            v = "\n".join(str(x) for x in v)
        if v is None or str(v).strip().lower() in ("", "null", "none", "无"):
            return None
        return str(v)

    @field_validator("say")
    @classmethod
    def _say(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("say 不能为空")
        return v


@dataclass
class GenResult:
    say: str
    note: Optional[str]
    guard: GuardReport


def _messages(system: str, history: list[tuple[str, str]], user_text: str, sandwich: Optional[str]) -> list[dict]:
    content = user_text + (f"\n\n{sandwich}" if sandwich else "")
    return [{"role": "system", "content": system}, *history_messages(history), {"role": "user", "content": content}]


def generate_reply(llm: LLMClient, *, catalog: Catalog, role: RoleCard, plan: StrategyPlan,
                   history: list[tuple[str, str]], user_text: str, memory_text: str = "", canary: str = "",
                   extra_instruction: Optional[str] = None, feedback: Optional[str] = None,
                   sandwich: Optional[str] = None, model: Optional[str] = None) -> ReplyOut:
    strategy = catalog.strategy(plan.primary)
    secondary = catalog.strategy(plan.secondary) if plan.secondary and plan.secondary != plan.primary else None
    system = render("generate.md", role=role, strategy=strategy, secondary=secondary, plan=plan,
                    role_note=role.strategy_notes.get(plan.primary, ""), extra_instruction=extra_instruction,
                    memory_text=memory_text, canary=canary, feedback=feedback)
    return chat_model(llm, _messages(system, history, user_text, sandwich), ReplyOut, model=model, temperature=0.8)


def direct_reply(llm: LLMClient, *, role: RoleCard, history: list[tuple[str, str]], user_text: str,
                 memory_text: str = "", canary: str = "", guard_note: Optional[str] = None,
                 extra_instruction: Optional[str] = None, feedback: Optional[str] = None,
                 sandwich: Optional[str] = None, model: Optional[str] = None) -> ReplyOut:
    system = render("direct.md", role=role, extra_instruction=extra_instruction, memory_text=memory_text,
                    canary=canary, guard_note=guard_note, feedback=feedback)
    return chat_model(llm, _messages(system, history, user_text, sandwich), ReplyOut, model=model, temperature=0.8)


def truncate_speech(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    ends = [m.end() for m in re.finditer(r"[。！？!?…]", cut)]
    if ends and ends[-1] >= max_chars * 0.4:
        return cut[:ends[-1]]
    return cut.rstrip("，、；,;") + "。"


def reply_with_guard(produce: Callable[[Optional[str]], ReplyOut], *, role: RoleCard, canary: str, max_chars: int,
                     verdict: InputVerdict, seed: str, user_text: str = "",
                     response_checker: Optional[Callable[[str, str], list[OutputIssue]]] = None) -> GenResult:
    """生成 → 可朗读化 → 检查 →（最多重写一次）→ 仍不合格则兜底。"""
    report = GuardReport(input=verdict.model_copy(deep=True))

    def fallback(attempt: int) -> GenResult:
        report.action, report.attempts = "fallback", attempt
        return GenResult(choose_fallback(role, fallback_category(report.output_issues), seed), None, report)

    feedback: Optional[str] = None
    for attempt in (1, 2):
        try:
            out = produce(feedback)
        except ContentBlocked as e:
            if e.side == "input":
                report.input.blocked_by_provider = True
                report.input.sources = list(dict.fromkeys([*report.input.sources, "dashscope"]))
                report.output_issues.append(OutputIssue(kind="blocked", detail="百炼内容安全拦截了输入",
                                                        severity="fallback"))
                return fallback(attempt)
            report.output_issues.append(OutputIssue(kind="blocked", detail="百炼内容安全拦截了输出",
                                                    severity="rewrite"))
            if attempt == 2:
                return fallback(attempt)
            feedback = "上一版回复被内容安全拦截了，请换一种更稳妥、更日常的说法。"
            continue

        sp = make_speakable(out.say, role.name)
        note = finalize_note(out.note, sp.moved)
        issues = check_output(sp.say, note, role=role, canary=canary, max_chars=max_chars, list_lines=sp.list_lines)
        if response_checker is not None and not any(i.severity == "fallback" for i in issues):
            issues += response_checker(user_text, sp.say)
        report.output_issues += [OutputIssue(kind="format", detail=f, severity="fixed") for f in sp.fixes]
        report.output_issues += issues
        level = worst(issues)
        if level == "pass":
            report.action = "rewritten" if attempt > 1 else ("cleaned" if sp.fixes else "pass")
            report.attempts = attempt
            return GenResult(sp.say, note, report)
        if level == "fallback":
            return fallback(attempt)
        hard = [i for i in issues if i.severity == "rewrite" and i.kind not in SOFT_KINDS]
        if attempt == 2:
            if hard:
                return fallback(attempt)
            report.action, report.attempts = "rewritten", attempt
            return GenResult(truncate_speech(sp.say, max_chars) or sp.say, note, report)
        feedback = rewrite_feedback(issues)
    return fallback(2)  # pragma: no cover
