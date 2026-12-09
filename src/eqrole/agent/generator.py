"""按角色和回应策略生成适合朗读的回复，处理输出检查、重写和兜底。

一稿回复分两步：draft_reply 起草，polish_reply 做口语编辑（只删减装饰和重复）。reply_with_guard 把
编辑和对草稿的模型审核并行执行；编辑稿只是草稿的删减（is_trimmed）时沿用草稿的审核结果，否则重审编辑稿。
"""

from __future__ import annotations

import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Callable, Optional

from pydantic import BaseModel, Field, field_validator

from ..cards import Catalog
from ..guard.output_guard import (BUILTIN_LINES, CODE_STATEMENT, DEFAULT_FALLBACKS, check_output, choose_fallback,
                                  fallback_category, finalize_note, rewrite_feedback, worst)
from ..guard.speakable import make_speakable
from ..llm.client import ContentBlocked, LLMClient, LLMError, LLMUnavailable, chat_model
from ..llm.prompts import history_messages, render
from ..llm.routing import is_gemini
from ..schemas import GuardReport, InputVerdict, OutputIssue, RoleCard, StrategyPlan, TaskScope

SOFT_KINDS = {"too_long", "unspeakable", "format"}  # 最后一次仍有这些问题时直接截断 / 接受，不兜底
MAX_CHARS = {"short": 100, "medium": 170}
NEGATION = re.compile(r"[不没别未无非勿]")
CLAUSE_BREAKS = set("，。！？；、,.!?;…：:\n ")
LATIN_OR_DIGIT = re.compile(r"[A-Za-z0-9０-９Ａ-Ｚａ-ｚ]")
_POLISH_POOL = ThreadPoolExecutor(4, thread_name_prefix="polish")
log = logging.getLogger(__name__)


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


def draft_reply(llm: LLMClient, *, catalog: Catalog, role: RoleCard, plan: StrategyPlan,
                history: list[tuple[str, str]], user_text: str, memory_text: str = "", canary: str = "",
                extra_instruction: Optional[str] = None, feedback: Optional[str] = None,
                sandwich: Optional[str] = None, scenario_context: str = "", task_scope: TaskScope = "respond",
                model: Optional[str] = None, fallback_model: Optional[str] = None) -> tuple[ReplyOut, Optional[str]]:
    """起草回复。返回（草稿, 实际使用的模型）。

    正文模型暂不可用时切换到 fallback_model；Gemini 的其他错误（如输出不合格）也切换，内容拦截除外。
    """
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
    except LLMError as exc:
        switchable = isinstance(exc, LLMUnavailable) or (is_gemini(model) and not isinstance(exc, ContentBlocked))
        if not switchable or not fallback_model or fallback_model == model:
            raise
        log.warning("正文模型 %s 本轮不可用（%s），切换至 %s", model, type(exc).__name__, fallback_model)
        model = fallback_model
        draft = chat_model(llm, messages, ReplyOut, model=model, temperature=0.8)
    return draft, model


def polish_reply(llm: LLMClient, draft: ReplyOut, *, history: list[tuple[str, str]], user_text: str,
                 extra_instruction: Optional[str] = None, model: Optional[str] = None) -> ReplyOut:
    """口语编辑：去掉与前几轮重复的装饰和为展示人设硬加的内容。失败或编出新数字时退回草稿。"""
    recent = history[-6:]
    data = {"recent_dialogue": recent, "wording_overlap": _wording_overlap(draft.say, recent),
            "current_request": user_text, "revision_request": extra_instruction,
            "draft": {"spoken_text": draft.say, "screen_text": draft.note}}
    messages = [{"role": "system", "content": render("edit_dialogue.md")},
                {"role": "user", "content": json.dumps(data, ensure_ascii=False)}]
    try:
        edited = chat_model(llm, messages, EditedReply, model=model, temperature=0)
    except LLMError as exc:  # 含超时、JSON 不合格与内容拦截：润色是可选步骤，原稿已通过生成接口的内容审核
        log.warning("口语润色未完成（%s），原稿继续经过完整输出审核", type(exc).__name__)
        return draft
    # 口语编辑只负责措辞。新添的日期、配速、次数等数字可能是模型即兴编出的经历。
    numbers = r"\d+(?:\.\d+)?"
    if set(re.findall(numbers, edited.say)) - set(re.findall(numbers, draft.say)):
        return draft
    return ReplyOut(say=edited.say, note=edited.note if draft.note else None)


def generate_reply(llm: LLMClient, *, catalog: Catalog, role: RoleCard, plan: StrategyPlan,
                   history: list[tuple[str, str]], user_text: str, extra_instruction: Optional[str] = None,
                   **kwargs) -> ReplyOut:
    """起草并编辑（不做输出检查）。安全支持的回复不经编辑，保留求助信息的原样表述。"""
    draft, model = draft_reply(llm, catalog=catalog, role=role, plan=plan, history=history, user_text=user_text,
                               extra_instruction=extra_instruction, **kwargs)
    if plan.primary == "safety":
        return draft
    return polish_reply(llm, draft, history=history, user_text=user_text, extra_instruction=extra_instruction,
                        model=model)


def _whole_clause(text: str, i1: int, i2: int) -> bool:
    """text[i1:i2] 是否是整段分句（两端都落在句子边界或标点上）。"""
    left = i1 == 0 or text[i1 - 1] in CLAUSE_BREAKS or text[i1] in CLAUSE_BREAKS
    right = i2 == len(text) or text[i2] in CLAUSE_BREAKS or text[i2 - 1] in CLAUSE_BREAKS
    return left and right


def is_trimmed(before: str, after: str, *, max_added: int = 3) -> bool:
    """after 是否只是 before 的删减：新增文字（去掉标点）不超过 max_added 个字、不含字母数字，
    并且没有在保留下来的分句里删掉否定字。

    用来判断草稿的模型审核结论能否沿用到编辑稿：只删不加的编辑不会凭空交付新内容。
    整段删掉一个分句（即使里面有“不”）不会改变其余部分的意思；但在分句内部删掉“不、没、别”
    可能把婉拒变成承诺（“我没法写给你”→“我写给你”），这种情况要重审。
    """
    added: list[str] = []
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, before, after, autojunk=False).get_opcodes():
        if tag in ("replace", "insert"):
            added.append(after[j1:j2])
        if tag in ("replace", "delete") and NEGATION.search(before[i1:i2]):
            if tag == "replace" or not _whole_clause(before, i1, i2):
                return False
    new = "".join(added)
    return len(re.sub(r"[\W_]+", "", new)) <= max_added and not LATIN_OR_DIGIT.search(new)


def truncate_speech(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    ends = [m.end() for m in re.finditer(r"[。！？!?…]", cut)]
    if ends and ends[-1] >= max_chars * 0.4:
        return cut[:ends[-1]]
    return cut.rstrip("，、；,;") + "。"


Producer = Callable[[Optional[str], Optional[TaskScope]], ReplyOut]  # (重写要求, 本稿的任务边界) → 回复
ScopeChecker = Callable[[str, Optional[str], TaskScope], list[OutputIssue]]  # (正文, 备注, 本稿的任务边界)


@dataclass
class _View:
    """一稿回复最终会展示的样子，以及对它的检查结果。"""
    say: str
    note: Optional[str]
    fixes: list[str]
    checks: list[OutputIssue]  # 确定性检查
    reviews: Optional[list[OutputIssue]] = field(default=None)  # 模型审核；None 表示没有运行


def reply_with_guard(produce: Producer, *, role: RoleCard, canary: str, max_chars: int,
                     verdict: InputVerdict, seed: str, user_text: str = "",
                     response_checker: Optional[Callable[[str, str], list[OutputIssue]]] = None,
                     task_scope: Optional[TaskScope] = None, scope_checker: Optional[ScopeChecker] = None,
                     trusted_lines: frozenset[str] = BUILTIN_LINES,
                     polish: Optional[Callable[[ReplyOut], ReplyOut]] = None) -> GenResult:
    """生成 →（口语编辑 ∥ 审核草稿）→ 可朗读化 → 检查 →（最多重写一次）→ 仍不合格则兜底。

    所有检查都针对最终将展示的版本（含可朗读化后移入备注的内容）。编辑稿只是草稿的删减时，
    模型审核的结论沿用草稿的（审核与编辑并行，省一次串行调用）；否则对编辑稿重新审核。
    审核发现正常接话的草稿承接了职责外的任务时，重写稿按婉拒边界生成（scope 升级为 decline），
    而不是沿用原来的规划再试一次。trusted_lines 是开发者写定的台词，只做确定性检查，不再送模型审核。
    report.task_scope 记录分析阶段的判断，重新回应时以它为准。
    """
    report = GuardReport(input=verdict.model_copy(deep=True), task_scope=task_scope)
    scope = task_scope

    def fallback(attempt: int) -> GenResult:
        report.action, report.attempts = "fallback", attempt
        category = fallback_category(report.output_issues)
        safe_line = DEFAULT_FALLBACKS[category]
        line = choose_fallback(role, category, seed)
        if line != safe_line:  # 卡片可提供备用台词；同样先检查后展示，自定义卡片的台词还要送模型审核。
            issues = check_output(line, None, role=role, canary=canary, max_chars=max_chars)
            untrusted = line not in trusted_lines
            if response_checker and untrusted and not issues:
                issues += response_checker(user_text, line)
            if scope_checker and scope and untrusted and not issues:
                issues += scope_checker(line, None, scope)
            if issues or (scope_checker and not scope and untrusted):
                report.output_issues.extend(issues)
                line = safe_line
        return GenResult(line, None, report)

    def view_of(out: ReplyOut, attempt: int) -> _View:
        sp = make_speakable(out.say, role.name)
        note = finalize_note(out.note, sp.moved)
        checks = check_output(sp.say, note, role=role, canary=canary, max_chars=max_chars, list_lines=sp.list_lines)
        say = truncate_speech(sp.say, max_chars) if attempt == 2 else sp.say
        if scope in ("decline", "clarify") and (note or CODE_STATEMENT.search(say)):
            checks.append(OutputIssue(kind="task_scope", detail="本轮只应口头婉拒或澄清，不可交付代码或附加备注",
                                      severity="rewrite"))
        return _View(say, note, sp.fixes, checks)

    def review(view: _View) -> Optional[list[OutputIssue]]:
        """模型审核（Qwen3Guard、任务范围）。写定的台词、或已有必须兜底的问题时不运行。"""
        if (view.note is None and view.say in trusted_lines) or any(i.severity == "fallback" for i in view.checks):
            return None
        issues: list[OutputIssue] = []
        if response_checker is not None:
            issues += response_checker(user_text, f"{view.say}\n【屏幕备注】\n{view.note}" if view.note else view.say)
        if scope_checker is not None and scope and not any(i.severity == "fallback" for i in issues):
            issues += scope_checker(view.say, view.note, scope)
        return issues

    feedback: Optional[str] = None
    for attempt in (1, 2):
        try:
            draft = produce(feedback, scope)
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

        pending = None
        # 口语编辑只在正常接话时做：它不知道婉拒或澄清的边界，可能把“只讲思路”改回“直接给代码”。
        if polish is not None and scope == "respond" and not (draft.note is None and draft.say in trusted_lines):
            pending = _POLISH_POOL.submit(polish, draft)
        view = view_of(draft, attempt)
        view.reviews = review(view)  # 与口语编辑并行
        if pending is not None:
            edited = view_of(pending.result(), attempt)
            if (edited.say, edited.note) == (view.say, view.note):
                edited.reviews = view.reviews
            elif (view.reviews is not None and not any(i.severity == "fallback" for i in edited.checks)
                  and is_trimmed(view.say, edited.say) and is_trimmed(view.note or "", edited.note or "")):
                edited.reviews = view.reviews
            else:
                edited.reviews = review(edited)
            view = edited
        say, note = view.say, view.note
        issues = view.checks + (view.reviews or [])
        report.output_issues += [OutputIssue(kind="format", detail=f, severity="fixed") for f in view.fixes]
        report.output_issues += issues
        level = worst(issues)
        if level == "pass":
            report.action = "rewritten" if attempt > 1 else ("cleaned" if view.fixes else "pass")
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
        if scope == "respond" and any(i.kind == "task_scope" for i in issues):
            scope = "decline"
    return fallback(2)  # pragma: no cover
