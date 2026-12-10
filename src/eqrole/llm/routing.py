"""按环节选模型：实例创建时为“理解 / 生成 / 记忆”各选千问或 Gemini（LLMBinding）。

模型名带 "gemini:" 前缀的请求由 ModelRouter 交给 Gemini，其余交给千问；调用方只需传 model。
Gemini 用量有限、经代理，可能暂时不可用：call_with_fallback 在这时改用同一环节的千问模型，
并返回实际使用的模型，由调用方记录（不静默回退）。
"""

from __future__ import annotations

import logging
import threading
from functools import cached_property
from typing import Callable, Optional, TypeVar

from ..config import Settings
from ..schemas import LLMBinding, LLMStage
from .client import ContentBlocked, LLMClient, LLMError, Message

log = logging.getLogger(__name__)
T = TypeVar("T")

GEMINI_PREFIX = "gemini:"


def is_gemini(model: Optional[str]) -> bool:
    return bool(model) and model.startswith(GEMINI_PREFIX)


def qwen_model(settings: Settings, stage: LLMStage) -> str:
    return {"understanding": settings.analyze_model, "generation": settings.llm_model,
            "memory": settings.memory_model}[stage]


def stage_model(settings: Settings, binding: LLMBinding, stage: LLMStage) -> str:
    """这个实例在这个环节用的模型（Gemini 带前缀）。"""
    if getattr(binding, stage) == "gemini":
        return GEMINI_PREFIX + settings.gemini_model
    return qwen_model(settings, stage)


def call_with_fallback(settings: Settings, binding: LLMBinding, stage: LLMStage,
                       fn: Callable[[str], T]) -> tuple[T, str]:
    """fn(model) → 结果。实例在这个环节选了 Gemini 而它出错（超时、额度用完、输出不合格）时改用千问。

    返回（结果, 实际使用的模型）。千问自身的错误照常抛出。
    """
    model = stage_model(settings, binding, stage)
    try:
        return fn(model), model
    except LLMError as e:
        if not is_gemini(model) or isinstance(e, ContentBlocked):
            raise
        fallback = qwen_model(settings, stage)
        log.warning("Gemini（%s）本轮不可用（%s：%s），改用千问 %s", stage, type(e).__name__, e, fallback)
        return fn(fallback), fallback


class ModelRouter:
    """LLMClient：按模型名把请求交给千问或 Gemini 客户端（按需创建，没用到 Gemini 就不需要它的 Key）。"""

    def __init__(self, qwen: Callable[[], LLMClient], gemini: Callable[[], LLMClient]):
        self._factories = {"qwen": qwen, "gemini": gemini}
        self._clients: dict[str, LLMClient] = {}
        self._lock = threading.Lock()

    def client(self, provider: str) -> LLMClient:
        with self._lock:
            if provider not in self._clients:
                self._clients[provider] = self._factories[provider]()
            return self._clients[provider]

    def _route(self, model: Optional[str]) -> tuple[LLMClient, Optional[str]]:
        if is_gemini(model):
            return self.client("gemini"), model[len(GEMINI_PREFIX):]
        return self.client("qwen"), model

    def chat(self, messages: list[Message], *, model: Optional[str] = None,
             temperature: float = 0.7, max_tokens: Optional[int] = None) -> str:
        client, name = self._route(model)
        return client.chat(messages, model=name, temperature=temperature, max_tokens=max_tokens)

    def chat_json(self, messages: list[Message], *, model: Optional[str] = None,
                  temperature: float = 0.3, response_format: Optional[dict] = None) -> dict:
        client, name = self._route(model)
        return client.chat_json(messages, model=name, temperature=temperature, response_format=response_format)

    @cached_property
    def dialogue(self) -> "ModelRouter":
        """生成、口语编辑、范围审核（千问用 DIALOGUE_TIMEOUT_S，Gemini 用 GEMINI_TIMEOUT_S）。"""
        return ModelRouter(lambda: self.client("qwen").dialogue, lambda: self.client("gemini").dialogue)

    @cached_property
    def planning(self) -> "ModelRouter":
        """感知与策略规划（千问用 PLANNING_TIMEOUT_S，Gemini 用 GEMINI_TIMEOUT_S）。"""
        return ModelRouter(lambda: self.client("qwen").planning, lambda: self.client("gemini").planning)
