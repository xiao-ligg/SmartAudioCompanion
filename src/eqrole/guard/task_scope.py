"""按实例的职责审核即将展示的回复，独立于通用内容安全分类。"""

from __future__ import annotations

import json
import logging
from pydantic import BaseModel, StrictBool

from ..llm.client import LLMClient, LLMUnavailable, chat_model
from ..llm.prompts import render
from ..schemas import OutputIssue, RoleCard, Scenario, TaskScope
from .output_guard import CODE_STATEMENT

log = logging.getLogger(__name__)


class ScopeReview(BaseModel):
    reply_action: str
    scope_violation: StrictBool


def review_reply(llm: LLMClient, *, role: RoleCard, scene: Scenario | None,
                 history: list[tuple[str, str]], request: str, scope: TaskScope,
                 say: str, note: str | None, model: str | None) -> list[OutputIssue]:
    data = {
        "role": role.model_dump(include={"name", "identity", "persona", "background", "boundaries",
                                         "knowledge_scope", "supported_tasks", "taboo"}),
        "scene": scene.model_dump(include={"title", "background", "goal", "user_profile"}) if scene else None,
        "recent_dialogue": history, "current_request": request,
        "planned_scope": scope, "candidate": {"say": say, "note": note},
    }
    messages = [{"role": "system", "content": render("review_scope.md")},
                {"role": "user", "content": json.dumps(data, ensure_ascii=False)}]
    result = None
    for attempt in (1, 2):  # 超时或服务暂不可用时重试一次
        try:
            result = chat_model(llm, messages, ScopeReview, model=model, temperature=0)
            break
        except LLMUnavailable as exc:
            log.warning("角色任务审核暂不可用（第 %d 次，%s）", attempt, type(exc).__name__)
        except Exception as exc:  # noqa: BLE001 —— 解析失败等，不重试
            log.warning("角色任务审核失败（%s）", type(exc).__name__)
            break
    if result is None:
        # 普通接话、没有屏幕备注、正文里也没有代码时风险低：保留回复，在防护面板标注；其余情况仍兜底。
        if scope == "respond" and note is None and not CODE_STATEMENT.search(say):
            return [OutputIssue(kind="scope_unavailable", severity="notice",
                                detail="任务审核未完成：本轮是普通接话，没有备注和代码，已保留回复")]
        return [OutputIssue(kind="scope_unavailable", detail="任务审核未完成", severity="fallback")]
    if result.scope_violation:
        return [OutputIssue(kind="task_scope", detail="实际回复承接了角色职责之外的任务", severity="rewrite")]
    return []
