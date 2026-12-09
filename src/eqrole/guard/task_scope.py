"""按实例的职责审核即将展示的回复，独立于通用内容安全分类。"""

from __future__ import annotations

import json
import logging
from pydantic import BaseModel, StrictBool

from ..llm.client import LLMClient, chat_model
from ..llm.prompts import render
from ..schemas import OutputIssue, RoleCard, Scenario, TaskScope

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
    try:
        result = chat_model(llm, messages, ScopeReview, model=model, temperature=0)
    except Exception as exc:
        log.warning("角色任务审核不可用（%s）", type(exc).__name__)
        return [OutputIssue(kind="scope_unavailable", detail="任务审核未完成", severity="fallback")]
    if result.scope_violation:
        return [OutputIssue(kind="task_scope", detail="实际回复承接了角色职责之外的任务", severity="rewrite")]
    return []
