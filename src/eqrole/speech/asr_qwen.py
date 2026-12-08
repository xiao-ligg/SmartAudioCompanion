"""千问 ASR：qwen3-asr-flash（OpenAI 兼容接口），顺带返回情绪标签与语种。

返回结构（官方文档）：choices[0].message.content 为文本；
choices[0].message.annotations[] 中 type=audio_info 的项含 emotion / language。
emotion 取值：surprised / neutral / happy / sad / disgusted / angry / fearful。
"""

from __future__ import annotations

import base64
from typing import Any

from ..config import Settings
from .base import ASRError, ASRResult

MAX_B64_BYTES = 10 * 1024 * 1024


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

    def transcribe(self, wav: bytes) -> ASRResult:
        b64 = base64.b64encode(wav).decode()
        if len(b64) > MAX_B64_BYTES:
            raise ASRError("音频过大（Base64 编码后超过 10MB），请缩短单句时长。")
        try:
            raw = self.client.chat.completions.with_raw_response.create(
                model=self.settings.asr_model,
                messages=[{
                    "role": "user",
                    "content": [{"type": "input_audio", "input_audio": {"data": f"data:audio/wav;base64,{b64}"}}],
                }],
                stream=False,
                extra_body={"asr_options": {"enable_itn": True}},
            )
            data = raw.http_response.json()
        except Exception as e:  # noqa: BLE001 - 统一转换为 ASRError
            raise ASRError(f"千问 ASR 调用失败：{e}") from e
        return parse_asr_response(data)
