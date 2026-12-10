"""供应商适配层：用 httpx.MockTransport 模拟 HTTP，验证请求构造与响应解析（不访问网络）。"""

import json

import httpx
import numpy as np
import pytest

from eqrole.llm.client import LLMError, chat_model, extract_json
from eqrole.schemas import StrategyPlan
from eqrole.speech.asr_qwen import QwenASR, parse_asr_response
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
