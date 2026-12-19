"""千问 ASR：qwen3-asr-flash（OpenAI 兼容接口），顺带返回情绪标签与语种。

返回结构（官方文档）：choices[0].message.content 为文本；
choices[0].message.annotations[] 中 type=audio_info 的项含 emotion / language。
emotion 取值：surprised / neutral / happy / sad / disgusted / angry / fearful。

上下文增强：messages 第一条放 system 消息（content 必须是 [{"type": "text", ...}] 列表，纯字符串会 400），
写入角色名和最近的对话，人名、术语更容易识别对（实测“子文”不带上下文时会识别成“此文”）。
代价是录音没有人声时，模型会把上下文原样当成识别结果输出。所以结果与上下文有一长段相同时，
不带上下文再识别一次，以那次为准（用户真的复述了上一句话时，只是多一次调用）。
"""

from __future__ import annotations

import base64
import re
from difflib import SequenceMatcher
from typing import Any

from ..config import Settings
from .base import ASRError, ASRResult

MAX_B64_BYTES = 10 * 1024 * 1024
MAX_CONTEXT_CHARS = 800
ECHO_CHARS = 12  # 识别结果和上下文有这么长的连续相同文字时，当作把上下文念了出来
_PLAIN = re.compile(r"[\W_]+")


def parse_asr_response(data: dict[str, Any]) -> ASRResult:
    try:
        msg = data["choices"][0]["message"]
    except (KeyError, IndexError, TypeError) as e:
        raise ASRError(f"ASR 返回格式异常：{str(data)[:300]}") from e
    content = msg.get("content") or ""
    if isinstance(content, list):  # 兼容 [{"text": ...}] 形式
        content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
    emotion = language = None
    for ann in msg.get("annotations") or []:
        if isinstance(ann, dict):
            emotion = ann.get("emotion") or emotion
            language = ann.get("language") or language
    return ASRResult(text=content.strip(), emotion=emotion, language=language, raw=data)


class QwenASR:
    name = "qwen3-asr"

    def __init__(self, settings: Settings, http_client=None):
        if not settings.dashscope_api_key:
            raise ASRError("未配置 DASHSCOPE_API_KEY，无法使用千问 ASR。")
        from openai import OpenAI

        self.settings = settings
        kwargs = {"http_client": http_client} if http_client is not None else {}
        self.client = OpenAI(api_key=settings.dashscope_api_key, base_url=settings.dashscope_base_url,
                             timeout=settings.llm_timeout_s, **kwargs)

    def transcribe(self, wav: bytes, context: str = "") -> ASRResult:
        """context：帮助识别的背景（角色名、最近的对话）。带上下文失败或疑似念出上下文时，不带上下文重试。"""
        b64 = base64.b64encode(wav).decode()
        if len(b64) > MAX_B64_BYTES:
            raise ASRError("音频过大（Base64 编码后超过 10MB），请缩短单句时长。")
        context = context.strip()[:MAX_CONTEXT_CHARS]
        if context:
            try:
                res = self._call(b64, context)
            except ASRError:
                res = None
            if res is not None and not echoes_context(res.text, context):
                return res
        return self._call(b64, "")

    def _call(self, b64: str, context: str) -> ASRResult:
        messages = [{"role": "system", "content": [{"type": "text", "text": context}]}] if context else []
        messages.append({
            "role": "user",
            "content": [{"type": "input_audio", "input_audio": {"data": f"data:audio/wav;base64,{b64}"}}],
        })
        try:
            raw = self.client.chat.completions.with_raw_response.create(
                model=self.settings.asr_model,
                messages=messages,
                stream=False,
                extra_body={"asr_options": {"enable_itn": True}},
            )
            data = raw.http_response.json()
        except Exception as e:  # noqa: BLE001 - 统一转换为 ASRError
            raise ASRError(f"千问 ASR 调用失败：{e}") from e
        return parse_asr_response(data)


def echoes_context(text: str, context: str) -> bool:
    """识别结果里有一长段和上下文完全相同（无人声时模型会把上下文原样输出）。"""
    a, b = _PLAIN.sub("", text), _PLAIN.sub("", context)
    if len(a) < ECHO_CHARS:
        return False
    m = SequenceMatcher(None, a, b, autojunk=False).find_longest_match(0, len(a), 0, len(b))
    return m.size >= ECHO_CHARS
