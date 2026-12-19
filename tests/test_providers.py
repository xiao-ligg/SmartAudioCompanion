"""供应商适配层：用 httpx.MockTransport 模拟 HTTP，验证请求构造与响应解析（不访问网络）。"""

import json

import httpx
import numpy as np
import pytest

from eqrole.llm.client import LLMError, chat_model, extract_json
from eqrole.schemas import StrategyPlan
from eqrole.speech.asr_qwen import QwenASR, echoes_context, parse_asr_response
from eqrole.speech.audio_utils import write_wav
from eqrole.speech.ser_emotion2vec import normalize_label


# ---------------------------------------------------------------- 千问 ASR
ASR_RESPONSE = {
    "choices": [{"finish_reason": "stop", "index": 0, "message": {
        "role": "assistant", "content": "没事啊，我挺好的。",
        "annotations": [{"language": "zh", "type": "audio_info", "emotion": "sad"}]}}],
    "object": "chat.completion", "created": 1, "model": "qwen3-asr-flash", "id": "x",
}


def test_parse_asr_response():
    r = parse_asr_response(ASR_RESPONSE)
    assert (r.text, r.emotion, r.language) == ("没事啊，我挺好的。", "sad", "zh")


def test_qwen_asr_request(settings):
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=ASR_RESPONSE)

    settings.dashscope_api_key = "k"
    asr = QwenASR(settings, http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    res = asr.transcribe(write_wav(np.zeros(1600, dtype=np.float32), 16000))
    assert res.emotion == "sad"
    assert seen["url"].endswith("/chat/completions")
    part = seen["body"]["messages"][0]["content"][0]
    assert part["type"] == "input_audio" and part["input_audio"]["data"].startswith("data:audio/wav;base64,")
    assert seen["body"]["asr_options"] == {"enable_itn": True}


def _asr_with(settings, answer):
    """answer(body) → (状态码, 识别文字)；返回 ASR 实例和收到的请求体列表。"""
    bodies = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append(body)
        code, text = answer(body)
        if code != 200:
            return httpx.Response(code, json={"error": {"message": "bad input"}})
        data = json.loads(json.dumps(ASR_RESPONSE))
        data["choices"][0]["message"]["content"] = text
        return httpx.Response(200, json=data)

    settings.dashscope_api_key = "k"
    asr = QwenASR(settings, http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    asr.client = asr.client.with_options(max_retries=0)
    return asr, bodies


CTX = "对话角色：金子文，物理系学生\n最近的对话：\n用户：我现在只记得PCB、running、ready这些概念"


def test_qwen_asr_sends_context_as_system_text(settings):
    asr, bodies = _asr_with(settings, lambda body: (200, "子文，PV操作我看书能懂。"))
    wav = write_wav(np.zeros(1600, dtype=np.float32), 16000)
    assert asr.transcribe(wav, CTX).text == "子文，PV操作我看书能懂。" and len(bodies) == 1
    system = bodies[0]["messages"][0]
    assert system["role"] == "system" and system["content"] == [{"type": "text", "text": CTX}]
    assert bodies[0]["messages"][1]["content"][0]["type"] == "input_audio"


def test_qwen_asr_retries_without_context_on_echo_or_error(settings):
    wav = write_wav(np.zeros(1600, dtype=np.float32), 16000)
    # 无人声时模型把上下文原样输出：不带上下文再识别一次
    asr, bodies = _asr_with(settings, lambda body: (200, CTX if body["messages"][0]["role"] == "system" else ""))
    assert asr.transcribe(wav, CTX).text == "" and len(bodies) == 2
    assert bodies[1]["messages"][0]["role"] == "user"
    # 带上下文的请求被拒绝时也退回不带上下文
    asr, bodies = _asr_with(settings, lambda body: (400, "") if body["messages"][0]["role"] == "system"
                            else (200, "我们能干翻友商吗？"))
    assert asr.transcribe(wav, CTX).text == "我们能干翻友商吗？" and len(bodies) == 2
    # 复述几个词不算念出上下文
    assert not echoes_context("PCB是什么来着？", CTX) and echoes_context("我现在只记得PCB、running、ready", CTX)


# ---------------------------------------------------------------- LLM 工具
def test_extract_json_with_fence():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('好的：{"a": {"b": 2}} 以上') == {"a": {"b": 2}}


def test_extract_json_from_one_assistant_message():
    reply = {"say": "我记得。", "note": None}
    message = {"role": "assistant", "content": json.dumps(reply, ensure_ascii=False)}
    assert extract_json(json.dumps([message])) == reply
    with pytest.raises(ValueError):
        extract_json(json.dumps([message, message]))
    with pytest.raises(ValueError):
        extract_json(json.dumps([{**message, "role": "user"}]))


def test_max_review_requests_boolean_fields_from_provider(settings, monkeypatch):
    from types import SimpleNamespace

    from eqrole.guard.task_scope import ScopeReview
    from eqrole.llm.client import QwenClient
    from eqrole.llm.routing import ModelRouter

    settings.dashscope_api_key = "test"
    client = QwenClient(settings)
    fields = {"reply_action": "安慰", "scope_violation": False, "language_mismatch": False, "style_issue": "none"}

    def create(**kwargs):
        fmt = kwargs["response_format"]
        assert fmt["type"] == "json_schema" and fmt["json_schema"]["strict"]
        schema = fmt["json_schema"]["schema"]
        assert set(schema["required"]) == set(fields)
        assert schema["properties"]["language_mismatch"]["type"] == "boolean"
        message = SimpleNamespace(content=json.dumps(fields))
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    monkeypatch.setattr(client, "_create", create)
    router = ModelRouter(lambda: client, lambda: None)
    result = chat_model(router, [], ScopeReview, model="qwen4-max", strict_output=True)
    assert result.model_dump() == fields


def test_chat_model_retries_then_fails():
    class Seq:
        def __init__(self, outs):
            self.outs, self.msgs = list(outs), []

        def chat_json(self, messages, *, model=None, temperature=0.3):
            self.msgs.append(messages)
            return self.outs.pop(0)

    llm = Seq([{"primary": "nonsense"}, {"primary": "listen"}])
    plan = chat_model(llm, [{"role": "user", "content": "x"}], StrategyPlan)
    assert plan.primary == "listen" and "不符合" in llm.msgs[1][-1]["content"]
    with pytest.raises(LLMError):
        chat_model(Seq([{"x": 1}, {"y": 2}]), [{"role": "user", "content": "x"}], StrategyPlan)


def test_emotion2vec_label_normalization():
    assert normalize_label("难过/sad") == "sad"
    assert normalize_label("<unk>") == "unknown"
