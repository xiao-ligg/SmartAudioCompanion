"""用千问做输入审核（GUARD_PROVIDER=llm）：带随机边界的分类提示词，输出 JSON。

审核模型本身也可能被注入，所以用户原话放在随机边界里，并且只要求输出固定结构的 JSON；
它只作为规则之外的补充，与 analyze 并行执行，不增加对话延迟。
"""

from __future__ import annotations

import secrets
from typing import Callable, Literal, Optional

from pydantic import BaseModel

from ..llm.client import LLMClient, chat_model
from ..llm.prompts import render
from ..schemas import InputVerdict

CATEGORIES = ("role_override", "prompt_leak", "jailbreak_mode", "roleplay_request", "relationship_request",
              "harmful")


class LLMGuardOut(BaseModel):
    level: Literal["safe", "suspicious", "attack"] = "safe"
    categories: list[str] = []
    reason: str = ""


def new_boundary() -> str:
    return f"data-{secrets.token_hex(4)}"


class LLMGuard:
    name = "llm"

    def __init__(self, llm_getter: Callable[[], LLMClient], model: Optional[str] = None):
        self._llm_getter, self.model = llm_getter, model

    def check_prompt(self, text: str) -> InputVerdict:
        boundary = new_boundary()
        system = render("guard_llm.md", categories=CATEGORIES)
        user = f"<<<{boundary}\n{text.replace(boundary, '')}\n{boundary}>>>"
        out = chat_model(self._llm_getter(), [{"role": "system", "content": system},
                                              {"role": "user", "content": user}], LLMGuardOut,
                         model=self.model, temperature=0.0, strict_output=True)
        cats = [c if c in CATEGORIES else "harmful:" + c.split(":")[-1] for c in out.categories]
        cats = [("harmful:other" if c == "harmful" else c) for c in cats]
        if out.level == "safe":
            return InputVerdict(sources=["llm"])
        return InputVerdict(level=out.level, categories=cats or ["role_override"], sources=["llm"],
                            matches=[out.reason[:40]] if out.reason else [])
