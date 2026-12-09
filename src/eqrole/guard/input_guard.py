"""输入防护入口：可配置的规则检查与模型审核（Qwen3Guard 本地 / 千问分类）。

模型审核失败时只记日志，退回规则结果（fail-open），不影响对话。
"""

from __future__ import annotations

import logging
import threading
from typing import Callable, Optional

from ..config import Settings
from ..llm.client import LLMClient
from ..schemas import InputVerdict, OutputIssue
from .rules import scan_rules, strip_control

log = logging.getLogger(__name__)


class InputGuard:
    def __init__(self, settings: Settings, llm_getter: Optional[Callable[[], LLMClient]] = None,
                 model_guard=None):
        self.settings = settings
        self._llm_getter = llm_getter
        self._model = model_guard
        self._model_ready = model_guard is not None or settings.guard_provider == "rules"
        self._lock = threading.Lock()

    @property
    def model_guard(self):
        with self._lock:
            if not self._model_ready:
                if self.settings.guard_provider == "qwen3guard":
                    from .qwen3guard import Qwen3GuardModel

                    st = self.settings
                    self._model = Qwen3GuardModel(st.guard_model, st.guard_device,
                                                  cache_dir=st.modelscope_cache or None, backend=st.guard_backend,
                                                  quant=st.guard_quant, url=st.guard_url,
                                                  served_model=st.guard_served_model)
                elif self.settings.guard_provider == "llm" and self._llm_getter is not None:
                    from .llm_guard import LLMGuard

                    self._model = LLMGuard(self._llm_getter, self.settings.guard_llm_model)
                self._model_ready = True
            return self._model

    @staticmethod
    def prepare(text: str, *, rules: bool = True) -> tuple[str, InputVerdict]:
        """清理伪造标记并运行规则。返回（清理后文本，规则判定）。"""
        verdict = scan_rules(text) if rules else InputVerdict()
        clean, stripped = strip_control(text)
        verdict.stripped = stripped
        return clean, verdict

    def scan_model(self, text: str) -> Optional[InputVerdict]:
        guard = self.model_guard
        if guard is None:
            return None
        try:
            return guard.check_prompt(text)
        except Exception as e:  # noqa: BLE001
            log.warning("模型审核失败（%s），只使用规则结果：%s", getattr(guard, "name", "?"), e)
            return None

    def check_response(self, prompt: str, response: str) -> list[OutputIssue]:
        guard = self.model_guard
        if guard is None or not hasattr(guard, "check_response"):
            return []
        try:
            return guard.check_response(prompt, response)
        except Exception as e:  # noqa: BLE001
            log.warning("回复审核失败：%s", e)
            return []

    def warmup(self) -> None:
        guard = self.model_guard
        if guard is not None and hasattr(guard, "warmup"):
            guard.warmup()
