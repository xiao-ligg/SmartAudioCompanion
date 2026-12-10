"""LLM 客户端：千问（DashScope）与 Gemini，都走 OpenAI 兼容接口。

pipeline 只依赖 LLMClient 协议，测试时可注入 FakeLLM。按环节选哪家模型见 llm/routing.py。
"""

from __future__ import annotations

import json
import re
from copy import copy
from functools import cached_property
from typing import Any, Optional, Protocol, TypeVar

from openai import APIConnectionError, APIStatusError
from pydantic import BaseModel, ValidationError

from ..config import Settings

T = TypeVar("T", bound=BaseModel)
Message = dict[str, Any]


class LLMError(RuntimeError):
    pass


class LLMUnavailable(LLMError):
    """上游服务暂时无法完成请求，可以重试。"""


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
        nested = body.get("error")
        code = code or body.get("code") or (nested.get("code") if isinstance(nested, dict) else None)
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
                  temperature: float = 0.3, response_format: Optional[dict] = None) -> dict: ...


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def extract_json(text: str) -> dict:
    """提取业务 JSON 对象，兼容模型把结果包装为一条 assistant 消息。"""
    cleaned = _FENCE.sub("", text.strip())
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start < 0 or end <= start:
            raise
        data = json.loads(cleaned[start:end + 1])
    match data:
        case [{"role": "assistant", "content": str(content)}]:
            data = json.loads(_FENCE.sub("", content.strip()))
    if not isinstance(data, dict):
        raise ValueError("需要单个 JSON 对象")
    return data


def chat_model(llm: LLMClient, messages: list[Message], model_cls: type[T], *,
               model: Optional[str] = None, temperature: float = 0.3, retries: int = 1,
               strict_output: bool = False) -> T:
    """请求 JSON 并用 pydantic 校验；失败时把错误反馈给模型重试。"""
    msgs = list(messages)
    options = {}
    if strict_output and model == "qwen4-max":
        schema = model_cls.model_json_schema()
        schema["additionalProperties"] = False
        options["response_format"] = {"type": "json_schema", "json_schema": {
            "name": model_cls.__name__, "schema": schema, "strict": True,
        }}
    last_err: Exception | None = None
    for _ in range(retries + 1):
        try:
            data = llm.chat_json(msgs, model=model, temperature=temperature, **options)
            return model_cls.model_validate(data)
        except (ValidationError, json.JSONDecodeError, ValueError) as e:
            last_err = e
            msgs = msgs + [{
                "role": "user",
                "content": f"上一次输出不符合要求的 JSON 结构，错误：{str(e)[:800]}\n请只输出修正后的完整 JSON。",
            }]
    raise LLMError(f"LLM 输出无法解析为 {model_cls.__name__}：{last_err}")


class QwenClient:
    name = "千问"

    def __init__(self, settings: Settings):
        if not settings.dashscope_api_key:
            raise LLMError("未配置 DASHSCOPE_API_KEY，请在 .env 中填写。")
        from openai import OpenAI

        self.settings = settings
        self.json_token_limit: Optional[int] = None
        self.client = OpenAI(
            api_key=settings.dashscope_api_key,
            base_url=settings.dashscope_base_url,
            timeout=settings.llm_timeout_s,
        )

    def _interactive(self, timeout_s: float) -> "QwenClient":
        # 同一个连接池。交互请求自行决定是否切换模型或重试，不叠加 SDK 的两次重试。
        client = copy(self)
        client.client = self.client.with_options(max_retries=0, timeout=min(timeout_s, self.settings.llm_timeout_s))
        client.json_token_limit = 1800
        return client

    @cached_property
    def dialogue(self) -> "QwenClient":
        """生成、口语编辑、范围审核。"""
        return self._interactive(self.settings.dialogue_timeout_s)

    @cached_property
    def planning(self) -> "QwenClient":
        """感知与策略规划（analyze / replan）。"""
        return self._interactive(self.settings.planning_timeout_s)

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
            if isinstance(e, APIConnectionError) or (isinstance(e, APIStatusError) and
                                                      (e.status_code in (408, 429) or e.status_code >= 500)):
                raise LLMUnavailable(f"{self.name}暂时没有响应，请稍后重试。") from e
            if isinstance(e, APIStatusError):
                raise LLMError(f"{self.name}服务拒绝了请求（HTTP {e.status_code}）。") from e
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
                  temperature: float = 0.3, response_format: Optional[dict] = None) -> dict:
        resp = self._create(
            model=model or self.settings.analyze_model,
            messages=messages,
            temperature=temperature,
            response_format=response_format or {"type": "json_object"},
            **({"max_tokens": self.json_token_limit} if self.json_token_limit else {}),
        )
        return extract_json(resp.choices[0].message.content or "")


class GeminiClient(QwenClient):
    """Gemini（OpenAI 兼容接口）。

    - 只有它走 GEMINI_PROXY，千问保持直连；
    - 思考模式在新模型上关不掉，用 reasoning_effort 压到 low；思考 token 计入输出上限，所以 JSON 不另设上限；
    - 用量有限：每次请求前经 UsageMeter 计数，达到每日上限时抛出 QuotaExceeded（属于 LLMUnavailable）。
    """

    name = "Gemini"

    def __init__(self, settings: Settings, *, meter=None, http_client=None):
        if not settings.gemini_api_key:
            raise LLMError("未配置 GEMINI_API_KEY，不能使用 Gemini。")
        from openai import DefaultHttpxClient, OpenAI

        if http_client is None and settings.gemini_proxy:
            http_client = DefaultHttpxClient(proxy=settings.gemini_proxy)
        self.settings, self.meter = settings, meter
        self.json_token_limit: Optional[int] = None
        # 不让 SDK 自动重试：每次请求都要计入用量；失败时由调用方改用千问。
        self.client = OpenAI(api_key=settings.gemini_api_key, base_url=settings.gemini_base_url,
                             timeout=settings.gemini_timeout_s, http_client=http_client, max_retries=0)

    def _interactive(self, timeout_s: float) -> "GeminiClient":
        client = copy(self)  # 经代理且带思考，统一用 GEMINI_TIMEOUT_S
        client.client = self.client.with_options(max_retries=0, timeout=self.settings.gemini_timeout_s)
        return client

    def _extra(self) -> dict:
        effort = self.settings.gemini_reasoning_effort.strip()
        return {"reasoning_effort": effort} if effort else {}

    def _headers(self) -> Optional[dict]:
        return None

    def _create(self, **kwargs):
        if self.meter is not None:
            self.meter.before_call()
        resp = super()._create(**kwargs)
        if self.meter is not None:
            self.meter.record(getattr(resp, "usage", None))
        return resp

    def chat(self, messages: list[Message], *, model: Optional[str] = None,
             temperature: float = 0.7, max_tokens: Optional[int] = None) -> str:
        return super().chat(messages, model=model or self.settings.gemini_model, temperature=temperature,
                            max_tokens=max_tokens)

    def chat_json(self, messages: list[Message], *, model: Optional[str] = None,
                  temperature: float = 0.3, response_format: Optional[dict] = None) -> dict:
        return super().chat_json(messages, model=model or self.settings.gemini_model, temperature=temperature,
                                 response_format=response_format)
