"""千问 LLM 客户端（DashScope OpenAI 兼容接口）。

pipeline 只依赖 LLMClient 协议，测试时可注入 FakeLLM。
"""

from __future__ import annotations

import json
import re
from typing import Any, Optional, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from ..config import Settings

T = TypeVar("T", bound=BaseModel)
Message = dict[str, Any]


class LLMError(RuntimeError):
    pass


class ContentBlocked(LLMError):
    """百炼内容安全拦截（HTTP 400，code=data_inspection_failed）。side 指出是输入还是输出被拦截。"""

    def __init__(self, side: str, message: str = ""):
        super().__init__(message or f"内容安全拦截（{side}）")
        self.side = side


def as_content_blocked(err: Exception) -> Optional[ContentBlocked]:
    """识别 data_inspection_failed；不是则返回 None。"""
    code = getattr(err, "code", None)
    body = getattr(err, "body", None)
    text = str(err)
    if isinstance(body, dict):
        code = code or body.get("code") or (body.get("error") or {}).get("code")
        text += " " + json.dumps(body, ensure_ascii=False)
    if code != "data_inspection_failed" and "data_inspection_failed" not in text \
            and "inappropriate content" not in text:
        return None
    side = "output" if "output data" in text.lower() else "input"
    return ContentBlocked(side, text[:300])


class LLMClient(Protocol):
    def chat(self, messages: list[Message], *, model: Optional[str] = None,
             temperature: float = 0.7, max_tokens: Optional[int] = None) -> str: ...

    def chat_json(self, messages: list[Message], *, model: Optional[str] = None,
                  temperature: float = 0.3) -> dict: ...


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def extract_json(text: str) -> dict:
    """容错解析：去掉 ``` 代码块包裹，截取第一个 { 到最后一个 }。"""
    cleaned = _FENCE.sub("", text.strip())
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start >= 0 and end > start:
            return json.loads(cleaned[start:end + 1])
        raise


def chat_model(llm: LLMClient, messages: list[Message], model_cls: type[T], *,
               model: Optional[str] = None, temperature: float = 0.3, retries: int = 1) -> T:
    """请求 JSON 并用 pydantic 校验；失败时把错误反馈给模型重试。"""
    msgs = list(messages)
    last_err: Exception | None = None
    for _ in range(retries + 1):
        try:
            data = llm.chat_json(msgs, model=model, temperature=temperature)
            return model_cls.model_validate(data)
        except (ValidationError, json.JSONDecodeError, ValueError) as e:
            last_err = e
            msgs = msgs + [{
                "role": "user",
                "content": f"上一次输出不符合要求的 JSON 结构，错误：{str(e)[:800]}\n请只输出修正后的完整 JSON。",
            }]
    raise LLMError(f"LLM 输出无法解析为 {model_cls.__name__}：{last_err}")


class QwenClient:
    def __init__(self, settings: Settings):
        if not settings.dashscope_api_key:
            raise LLMError("未配置 DASHSCOPE_API_KEY，请在 .env 中填写。")
        from openai import OpenAI

        self.settings = settings
        self.client = OpenAI(
            api_key=settings.dashscope_api_key,
            base_url=settings.dashscope_base_url,
            timeout=settings.llm_timeout_s,
        )

    def _extra(self) -> dict:
        return {"enable_thinking": self.settings.llm_enable_thinking}

    def _headers(self) -> Optional[dict]:
        if self.settings.dashscope_data_inspection:
            return {"X-DashScope-DataInspection": json.dumps({"input": "cip", "output": "cip"})}
        return None

    def _create(self, **kwargs):
        try:
            return self.client.chat.completions.create(extra_body=self._extra(), extra_headers=self._headers(),
                                                       **kwargs)
        except Exception as e:  # noqa: BLE001
            blocked = as_content_blocked(e)
            if blocked is not None:
                raise blocked from e
            raise

    def chat(self, messages: list[Message], *, model: Optional[str] = None,
             temperature: float = 0.7, max_tokens: Optional[int] = None) -> str:
        kwargs: dict[str, Any] = {}
        if max_tokens:
            kwargs["max_tokens"] = max_tokens
        resp = self._create(
            model=model or self.settings.llm_model,
            messages=messages,
            temperature=temperature,
            **kwargs,
        )
        return (resp.choices[0].message.content or "").strip()

    def chat_json(self, messages: list[Message], *, model: Optional[str] = None,
                  temperature: float = 0.3) -> dict:
        resp = self._create(
            model=model or self.settings.analyze_model,
            messages=messages,
            temperature=temperature,
            response_format={"type": "json_object"},
        )
        return extract_json(resp.choices[0].message.content or "")
