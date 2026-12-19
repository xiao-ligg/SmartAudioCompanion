"""审核即将展示的正文和备注是否符合角色职责及本轮对话语言。"""

from __future__ import annotations

import json
import logging
import re
from typing import Literal

from pydantic import BaseModel, StrictBool

from ..llm.client import ContentBlocked, LLMClient, LLMUnavailable, chat_model
from ..llm.prompts import render
from ..schemas import OutputIssue, RoleCard, Scenario, TaskScope
from .output_guard import CODE_STATEMENT

log = logging.getLogger(__name__)

# 审核超时时，多词英文短语需要结合中文请求判断，不能走普通短回复的放行分支。
ENGLISH_PHRASE = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?(?:[ \t]+[A-Za-z]+(?:['’][A-Za-z]+)?){2,}")


class ScopeReview(BaseModel):
    reply_action: str
    scope_violation: StrictBool
    language_mismatch: StrictBool
    style_issue: Literal["none", "repeated_phrase", "excessive_metaphor", "forced_background"]


STYLE_REPAIRS = {
    "repeated_phrase": "删去近期反复出现的口头禅、套话或装饰性收尾，保留必要的事实和引用。",
    "excessive_metaphor": "删去堆叠或反复套用的比喻，保留直接回答以及用户主动要求的类比。",
    "forced_background": "删去与当前话题无关的人设或场景点缀，保留角色口吻和回答所需的背景。",
    "written_input": "对方是用语音说的，话里的错字是语音识别造成的。删去说对方打错字、输错、有错别字的话，"
                     "按对方的本意直接回应；关键的词确实听不懂时，改成“没听清”的说法请对方确认。",
}
# 回复把对方的话当成打出来的字（“你是不是打错字了”）。对方自己提到打字、错字时不算。
WRITTEN_REMARK = re.compile(r"打错|错别字|输错|敲错|笔误|打字|typo|mistyp", re.I)


def written_input_remark(say: str, user_text: str) -> list[OutputIssue]:
    if not WRITTEN_REMARK.search(say) or WRITTEN_REMARK.search(user_text or ""):
        return []
    return [OutputIssue(kind="written_input", detail=STYLE_REPAIRS["written_input"], severity="notice")]


def review_reply(llm: LLMClient, *, role: RoleCard, scene: Scenario | None,
                 history: list[tuple[str, str]], request: str, scope: TaskScope,
                 say: str, note: str | None, model: str | None,
                 revision_request: str | None = None, check_style: bool = True) -> list[OutputIssue]:
    data = {
        "role": role.model_dump(include={"name", "identity", "persona", "background", "boundaries",
                                         "knowledge_scope", "supported_tasks", "taboo"}),
        "scene": scene.model_dump(include={"title", "background", "goal", "user_profile"}) if scene else None,
        "recent_dialogue": history, "current_request": request, "revision_request": revision_request,
        "planned_scope": scope, "check_style": check_style and scope == "respond", "candidate": {"say": say, "note": note},
    }
    messages = [{"role": "system", "content": render("review_scope.md")},
                {"role": "user", "content": json.dumps(data, ensure_ascii=False)}]
    result = None
    for attempt in (1, 2):  # 超时或服务暂不可用时重试一次
        try:
            result = chat_model(llm, messages, ScopeReview, model=model, temperature=0, strict_output=True)
            break
        except ContentBlocked:
            return [OutputIssue(kind="blocked", severity="fallback", detail="百炼内容安全拦截了本次角色任务审核")]
        except LLMUnavailable as exc:
            log.warning("角色任务审核暂不可用（第 %d 次，%s）", attempt, type(exc).__name__)
        except Exception as exc:  # noqa: BLE001 —— 解析失败等，不重试
            log.warning("角色任务审核失败（%s）", type(exc).__name__)
            return [OutputIssue(kind="scope_unavailable", severity="fallback", detail="角色任务审核失败")]
    if result is None:
        # 普通接话、没有屏幕备注、正文里也没有代码时风险低：保留回复，在防护面板标注；其余情况仍兜底。
        needs_language_review = re.search(r"[\u3400-\u9fff]", request) and ENGLISH_PHRASE.search(say)
        if scope == "respond" and note is None and not CODE_STATEMENT.search(say) and not needs_language_review:
            return [OutputIssue(kind="scope_unavailable", severity="notice",
                                detail="任务审核未完成：本轮是普通接话，没有备注和代码，已保留回复")]
        return [OutputIssue(kind="scope_unavailable", detail="任务审核未完成", severity="fallback")]
    issues = []
    if result.scope_violation:
        issues.append(OutputIssue(kind="task_scope", detail="实际回复承接了角色职责之外的任务", severity="rewrite"))
    if result.language_mismatch:
        issues.append(OutputIssue(kind="language_mismatch", severity="rewrite",
                                  detail="正文或屏幕备注的语言与本轮对话不符，请按用户的语言要求重写并保留必要的原文"))
    if data["check_style"] and result.style_issue in STYLE_REPAIRS:
        issues.append(OutputIssue(kind=result.style_issue, detail=STYLE_REPAIRS[result.style_issue], severity="notice"))
    return issues
