"""按角色和回应策略生成适合朗读的回复，处理输出检查、重写和兜底。"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Callable, Optional

from pydantic import BaseModel, Field, field_validator

from ..cards import Catalog
from ..guard.output_guard import (CODE_STATEMENT, DEFAULT_FALLBACKS, check_output, choose_fallback, fallback_category, finalize_note,
                                  rewrite_feedback, worst)
from ..guard.speakable import make_speakable
from ..llm.client import ContentBlocked, LLMClient, LLMUnavailable, chat_model
from ..llm.prompts import history_messages, render
from ..schemas import GuardReport, InputVerdict, OutputIssue, RoleCard, StrategyPlan, TaskScope

SOFT_KINDS = {"too_long", "unspeakable", "format"}  # 最后一次仍有这些问题时直接截断 / 接受，不兜底
MAX_CHARS = {"short": 100, "medium": 170}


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


class EditedReply(ReplyOut):
    say: str = Field(validation_alias="spoken_text")
    note: Optional[str] = Field(default=None, validation_alias="screen_text")


def _messages(system: str, history: list[tuple[str, str]], user_text: str, sandwich: Optional[str]) -> list[dict]:
    content = user_text + (f"\n\n{sandwich}" if sandwich else "")
    return [{"role": "system", "content": system}, *history_messages(history), {"role": "user", "content": content}]


def _wording_overlap(say: str, history: list[tuple[str, str]]) -> list[str]:
    """标出草稿与此前角色台词的重合处，交给编辑按语境判断是否应该保留。"""
    phrases = []
    spoken = re.sub(r"[\W_]+", "", say)
    for _, previous in reversed(history):
        earlier = re.sub(r"[\W_]+", "", previous)
        for match in SequenceMatcher(None, spoken, earlier, autojunk=False).get_matching_blocks():
            phrase = spoken[match.a:match.a + match.size]
            if len(phrase) >= 5 and phrase not in phrases:
                phrases.append(phrase)
    return phrases


def generate_reply(llm: LLMClient, *, catalog: Catalog, role: RoleCard, plan: StrategyPlan,
                   history: list[tuple[str, str]], user_text: str, memory_text: str = "", canary: str = "",
                   extra_instruction: Optional[str] = None, feedback: Optional[str] = None,
                   sandwich: Optional[str] = None, scenario_context: str = "", task_scope: TaskScope = "respond",
                   model: Optional[str] = None, fallback_model: Optional[str] = None) -> ReplyOut:
    strategy = catalog.strategy(plan.primary)
    secondary = catalog.strategy(plan.secondary) if plan.secondary and plan.secondary != plan.primary else None
    system = render("generate.md", role=role, strategy=strategy, secondary=secondary, plan=plan,
                    role_note=role.strategy_notes.get(plan.primary, ""), task_scope=task_scope,
                    memory_text=memory_text, scenario_context=scenario_context, canary=canary, feedback=feedback,
                    revision_request=extra_instruction)
    request = user_text + (f"\n【用户对这次回应的补充要求】{extra_instruction}" if extra_instruction else "")
    messages = _messages(system, history, request, sandwich)
    try:
        draft = chat_model(llm, messages, ReplyOut, model=model, temperature=0.8)
    except LLMUnavailable:
        if not fallback_model or fallback_model == model:
            raise
        logging.getLogger(__name__).warning("正文模型 %s 暂不可用，本轮切换至 %s", model, fallback_model)
        model = fallback_model
        draft = chat_model(llm, messages, ReplyOut, model=model, temperature=0.8)
    if plan.primary == "safety":
        return draft

    recent = history[-6:]
    data = {"recent_dialogue": recent, "wording_overlap": _wording_overlap(draft.say, recent),
            "current_request": user_text, "revision_request": extra_instruction,
            "draft": {"spoken_text": draft.say, "screen_text": draft.note}}
    messages = [{"role": "system", "content": render("edit_dialogue.md")},
                {"role": "user", "content": json.dumps(data, ensure_ascii=False)}]
    try:
        edited = chat_model(llm, messages, EditedReply, model=model, temperature=0)
    except LLMUnavailable:
        logging.getLogger(__name__).warning("口语润色服务暂不可用，原稿继续经过完整输出审核")
        return draft
    # 口语编辑只负责措辞。新添的日期、配速、次数等数字可能是模型即兴编出的经历。
    numbers = r"\d+(?:\.\d+)?"
    if set(re.findall(numbers, edited.say)) - set(re.findall(numbers, draft.say)):
        return draft
    return ReplyOut(say=edited.say, note=edited.note if draft.note else None)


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
                     response_checker: Optional[Callable[[str, str], list[OutputIssue]]] = None,
                     task_scope: Optional[TaskScope] = None,
                     scope_checker: Optional[Callable[[str, Optional[str]], list[OutputIssue]]] = None) -> GenResult:
    """生成 → 可朗读化 → 检查 →（最多重写一次）→ 仍不合格则兜底。"""
    report = GuardReport(input=verdict.model_copy(deep=True), task_scope=task_scope)

    def fallback(attempt: int) -> GenResult:
        report.action, report.attempts = "fallback", attempt
        category = fallback_category(report.output_issues)
        safe_line = DEFAULT_FALLBACKS[category]
        line = choose_fallback(role, category, seed)
        if line != safe_line:  # 自定义卡片可提供备用台词；同样先审后展示。
            issues = check_output(line, None, role=role, canary=canary, max_chars=max_chars)
            if response_checker and not issues:
                issues += response_checker(user_text, line)
            if scope_checker and task_scope and not issues:
                issues += scope_checker(line, None)
            if issues or (scope_checker and not task_scope):
                report.output_issues.extend(issues)
                line = safe_line
        return GenResult(line, None, report)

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
        # 所有外部检查均查看最终将展示的版本（含可朗读化后移入备注的内容）。
        say = truncate_speech(sp.say, max_chars) if attempt == 2 else sp.say
        if task_scope in ("decline", "clarify") and (note or CODE_STATEMENT.search(say)):
            issues.append(OutputIssue(kind="task_scope", detail="本轮只应口头婉拒或澄清，不可交付代码或附加备注",
                                      severity="rewrite"))
        if not any(i.severity == "fallback" for i in issues):
            if response_checker is not None:
                issues += response_checker(user_text, f"{say}\n【屏幕备注】\n{note}" if note else say)
            if scope_checker is not None and not any(i.severity == "fallback" for i in issues):
                issues += scope_checker(say, note)
        report.output_issues += [OutputIssue(kind="format", detail=f, severity="fixed") for f in sp.fixes]
        report.output_issues += issues
        level = worst(issues)
        if level == "pass":
            report.action = "rewritten" if attempt > 1 else ("cleaned" if sp.fixes else "pass")
            report.attempts = attempt
            return GenResult(say, note, report)
        if level == "fallback":
            return fallback(attempt)
        hard = [i for i in issues if i.severity == "rewrite" and i.kind not in SOFT_KINDS]
        if attempt == 2:
            if hard:
                return fallback(attempt)
            report.action, report.attempts = "rewritten", attempt
            return GenResult(say, note, report)
        feedback = rewrite_feedback(issues)
    return fallback(2)  # pragma: no cover
