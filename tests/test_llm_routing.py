"""按环节选模型（千问 / Gemini）：路由、Gemini 客户端请求格式、用量计数、回退。不发真实请求。"""

import json

import httpx
import pytest

from eqrole.llm.client import ContentBlocked, GeminiClient, LLMError, LLMUnavailable
from eqrole.llm.routing import ModelRouter, call_with_fallback, is_gemini, stage_model
from eqrole.llm.usage import QuotaExceeded, UsageMeter
from eqrole.schemas import LLMBinding


class _Recorder:
    def __init__(self, name):
        self.name, self.seen = name, []
        self.dialogue = self.planning = self

    def chat_json(self, messages, *, model=None, temperature=0.3, response_format=None):
        self.seen.append(model)
        return {"by": self.name}

    def chat(self, messages, *, model=None, temperature=0.7, max_tokens=None):
        self.seen.append(model)
        return self.name


def test_router_dispatches_by_prefix_and_creates_gemini_lazily():
    qwen, gemini, made = _Recorder("qwen"), _Recorder("gemini"), []
    router = ModelRouter(lambda: qwen, lambda: made.append(1) or gemini)
    assert router.chat_json([], model="qwen3.8-flash") == {"by": "qwen"} and not made  # 没用到 Gemini 就不创建
    assert router.planning.chat_json([], model="gemini:gemini-4-hydrogen") == {"by": "gemini"}
    assert router.dialogue.chat([], model="qwen4-max") == "qwen"
    assert qwen.seen == ["qwen3.8-flash", "qwen4-max"] and gemini.seen == ["gemini-4-hydrogen"]  # 去掉前缀再交给 Gemini


def test_stage_model_follows_binding(settings):
    b = LLMBinding(understanding="gemini")
    assert stage_model(settings, b, "understanding") == "gemini:" + settings.gemini_model
    assert stage_model(settings, b, "generation") == settings.llm_model
    assert stage_model(settings, b, "memory") == settings.memory_model
    assert is_gemini("gemini:x") and not is_gemini("qwen4-max") and not is_gemini(None)


def test_call_with_fallback_switches_only_for_gemini(settings):
    b = LLMBinding(understanding="gemini")
    calls = []

    def flaky(model):
        calls.append(model)
        if is_gemini(model):
            raise LLMUnavailable("超时")
        return "ok"

    assert call_with_fallback(settings, b, "understanding", flaky) == ("ok", settings.analyze_model)
    assert calls == ["gemini:" + settings.gemini_model, settings.analyze_model]
    with pytest.raises(LLMUnavailable):  # 千问自身的错误照常抛出
        call_with_fallback(settings, LLMBinding(), "understanding", lambda m: (_ for _ in ()).throw(LLMUnavailable("x")))
    with pytest.raises(ContentBlocked):
        call_with_fallback(settings, b, "understanding", lambda m: (_ for _ in ()).throw(ContentBlocked("input")))
    # 输出不合格等其他 Gemini 错误也改用千问
    assert call_with_fallback(settings, b, "understanding",
                              lambda m: "ok" if not is_gemini(m) else (_ for _ in ()).throw(LLMError("bad json")))[0] == "ok"


def _gemini(settings, tmp_path, handler, **update):
    s = settings.model_copy(update={"gemini_api_key": "g-test", "gemini_reasoning_effort": "low", **update})
    meter = UsageMeter(tmp_path / "usage.json", s.timezone, s.gemini_daily_calls)
    return GeminiClient(s, meter=meter, http_client=httpx.Client(transport=httpx.MockTransport(handler))), meter


def _completion(content: str) -> dict:
    return {"id": "x", "object": "chat.completion", "created": 0, "model": "gemini-4-hydrogen",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150}}


def test_gemini_client_request_shape_and_usage(settings, tmp_path):
    seen = []

    def handler(request: httpx.Request):
        seen.append(request)
        return httpx.Response(200, json=_completion('```json\n{"ok": true}\n```'))

    client, meter = _gemini(settings, tmp_path, handler)
    assert client.planning.chat_json([{"role": "user", "content": "你好"}]) == {"ok": True}
    req = seen[0]
    body = json.loads(req.content)
    assert str(req.url).startswith("https://generativelanguage.googleapis.com/v1beta/openai/chat/completions")
    assert req.headers["authorization"] == "Bearer g-test"
    assert body["model"] == settings.gemini_model and body["reasoning_effort"] == "low"
    assert body["response_format"] == {"type": "json_object"}
    assert "max_tokens" not in body and "enable_thinking" not in body  # 思考 token 计入上限，不另设
    snap = meter.snapshot()
    assert (snap["calls"], snap["prompt_tokens"], snap["completion_tokens"]) == (1, 120, 30)


def test_gemini_daily_limit_stops_before_request(settings, tmp_path):
    seen = []
    client, meter = _gemini(settings, tmp_path, lambda r: seen.append(r) or httpx.Response(200, json=_completion("{}")),
                            gemini_daily_calls=1)
    client.chat_json([{"role": "user", "content": "1"}])
    with pytest.raises(QuotaExceeded):
        client.chat_json([{"role": "user", "content": "2"}])
    assert len(seen) == 1 and isinstance(QuotaExceeded("x"), LLMUnavailable)  # 按“暂不可用”回退到千问


def test_gemini_errors_map_to_unavailable(settings, tmp_path):
    client, _ = _gemini(settings, tmp_path, lambda r: httpx.Response(429, json={"error": {"message": "quota"}}))
    with pytest.raises(LLMUnavailable, match="Gemini"):
        client.planning.chat_json([{"role": "user", "content": "x"}])


def test_gemini_requires_key(settings):
    with pytest.raises(LLMError, match="GEMINI_API_KEY"):
        GeminiClient(settings)


def test_usage_meter_resets_daily(tmp_path, settings):
    path = tmp_path / "usage.json"
    path.write_text(json.dumps({"date": "2000-01-01", "calls": 9, "prompt_tokens": 1, "completion_tokens": 1}))
    snap = UsageMeter(path, settings.timezone).snapshot()
    assert snap["calls"] == 0 and snap["date"] != "2000-01-01"


def test_gemini_never_retries_silently(settings, tmp_path):
    seen = []
    client, meter = _gemini(settings, tmp_path, lambda r: seen.append(r) or httpx.Response(503, json={}))
    with pytest.raises(LLMUnavailable):
        client.chat_json([{"role": "user", "content": "x"}])  # 后台记忆用的基础客户端也不自动重试
    assert len(seen) == 1 and meter.snapshot()["calls"] == 1
