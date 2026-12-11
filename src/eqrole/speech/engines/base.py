"""适配器公共部分：能力声明、音色引用、本地 worker 的 HTTP 协议。"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Optional

import httpx
import numpy as np

from ...schemas import EMOTION_ZH, SegmentCue, SpeechSegment, TTSBinding
from ..audio_utils import AudioError, read_wav
from ..base import TTSError


@dataclass(frozen=True)
class EngineCaps:
    style: str = "none"  # instruct（自然语言指令）/ prefix（文本前括号描述）/ tags（行内标签）/ vector（情感向量）/ none
    native_speed: bool = False
    nonverbal: tuple[str, ...] = ()  # 支持的通用非语言声音
    emphasis: bool = False
    voice_kind: str = "library"  # preset（预设音色）/ library（音色库参考音频克隆）
    # 配音输入转换（speech/prep）：fish_tags / qwen_audio / emo_vector / instruct；None 表示只用确定性映射
    prep: Optional[str] = None

    def summary(self) -> dict:
        return {"style": self.style, "native_speed": self.native_speed, "nonverbal": list(self.nonverbal),
                "emphasis": self.emphasis, "voice_kind": self.voice_kind, "prep": self.prep}


@dataclass
class VoiceRef:
    id: str
    name: str
    kind: str  # preset / library
    preset: Optional[str] = None
    ref_audio: Optional[Path] = None
    ref_text: str = ""
    description: str = ""
    params: dict[str, Any] = field(default_factory=dict)  # 预设音色附带的请求参数（如千问的 language_hints）


class CuedSegment(SpeechSegment):
    """渲染时用的导演段：附上这个引擎的输入转换结果（没有或已作废时为 None）。"""

    cue: Optional[SegmentCue] = None


def cue_of(seg: SpeechSegment) -> Optional[SegmentCue]:
    return getattr(seg, "cue", None)


def merge_cues(group: list[SpeechSegment]) -> Optional[SegmentCue]:
    """一组连续合成的段合并成一个输入：正文按段拼接（有标签用标签版），全局参数取第一段。"""
    cues = [cue_of(s) for s in group]
    if not any(cues):
        return None
    first = next(c for c in cues if c)
    tagged = "".join((c.tagged_text if c and c.tagged_text else s.text) for s, c in zip(group, cues))
    return SegmentCue(source_text="".join(s.text for s in group),
                      tagged_text=tagged if any(c and c.tagged_text for c in cues) else None,
                      instruction=(cues[0] or first).instruction, emo_weights=(cues[0] or first).emo_weights)


@dataclass
class SegmentAudio:
    samples: np.ndarray
    sr: int
    infer_ms: int
    native_speed: bool = False
    request: dict[str, Any] = field(default_factory=dict)
    dropped: list[str] = field(default_factory=list)


def intensity_words(i: float) -> str:
    return "情绪很淡" if i < 0.2 else "情绪克制" if i < 0.4 else "情绪适中"


def zh_style(seg: SpeechSegment, base_style: str) -> str:
    """给支持中文自然语言风格的引擎（Qwen3-TTS instruct、VoxCPM2 括号描述、千问云端）用。"""
    parts = [seg.style or base_style]
    if seg.emotion != "neutral":
        parts.append(f"语气{EMOTION_ZH[seg.emotion]}")
    parts += [intensity_words(seg.emotion_intensity), "自然，不夸张"]
    return "，".join(dict.fromkeys(p for p in parts if p))


def common_dropped(seg: SpeechSegment, caps: EngineCaps) -> list[str]:
    dropped = []
    if seg.nonverbal and seg.nonverbal not in caps.nonverbal:
        dropped.append(f"非语言声音（{seg.nonverbal}）")
    if seg.emphasis and not caps.emphasis:
        dropped.append("强调词")
    if caps.style == "none" and (seg.style or seg.emotion != "neutral"):
        dropped.append("风格与情绪")
    return dropped


def decode_audio(content: bytes, content_type: str = "", pcm_sr: int = 44100) -> tuple[np.ndarray, int]:
    """WAV 直接解析；PCM16（audio/pcm、octet-stream）按给定采样率解析。"""
    if content[:4] == b"RIFF":
        try:
            return read_wav(content)
        except AudioError as e:
            raise TTSError(f"引擎返回的 WAV 无法解析：{e}") from e
    if "pcm" in content_type or "octet-stream" in content_type:
        x = np.frombuffer(content[: len(content) // 2 * 2], dtype="<i2").astype(np.float32) / 32768.0
        return x, pcm_sr
    raise TTSError(f"引擎返回了无法识别的音频（{content_type or '未知类型'}，{len(content)} 字节）")


class EngineAdapter:
    """所有适配器的基类。子类实现 caps 与 synthesize_segment。"""

    caps = EngineCaps()
    inline_speed_tolerance = 0.0

    def __init__(self, engine_id: str, options: dict, url: Optional[str], http: httpx.Client, settings=None):
        self.engine_id, self.options, self.url, self.http, self.settings = engine_id, options or {}, url, http, settings

    def synthesize_segment(self, seg: SpeechSegment, voice: VoiceRef, binding: TTSBinding) -> SegmentAudio:
        raise NotImplementedError

    def delivery_key(self, seg: SpeechSegment, binding: TTSBinding):
        """一次请求只有一个全局控制值；比较实际送给该引擎的表达参数。"""
        if self.caps.style in ("instruct", "prefix"):
            return self.instruction(seg, binding)
        return seg.emotion

    def instruction(self, seg: SpeechSegment, binding: TTSBinding) -> str:
        """自然语言风格指令：优先用输入转换写的，否则按导演标注拼出。"""
        cue = cue_of(seg)
        return cue.instruction if cue and cue.instruction else zh_style(seg, binding.base_style)

    def can_continue(self, previous: SpeechSegment, following: SpeechSegment, binding: TTSBinding) -> bool:
        return (self.delivery_key(previous, binding) == self.delivery_key(following, binding)
                and not (following.nonverbal and following.nonverbal in self.caps.nonverbal)
                and not (following.emphasis and self.caps.emphasis))

    def groups(self, segments: list[SpeechSegment], binding: TTSBinding, *, manual: bool) -> Iterator[list[SpeechSegment]]:
        group: list[SpeechSegment] = []
        for seg in segments:
            if group:
                prev = group[-1]
                # 手动停顿精确兑现；自动脚本的短句间歇可由原标点自然承担。
                keep_pause = prev.needs_timed_pause(manual=manual)
                speed_change = round(abs(group[0].speed - seg.speed), 4)
                if (seg.part != prev.part or keep_pause or
                        speed_change > (0 if manual else self.inline_speed_tolerance) or
                        not self.can_continue(prev, seg, binding)):
                    yield group
                    group = []
            group.append(seg)
        if group:
            yield group

    def synthesize_group(self, group: list[SpeechSegment], voice: VoiceRef, binding: TTSBinding) -> SegmentAudio:
        update: dict[str, Any] = {"text": "".join(s.text for s in group)}
        if isinstance(group[0], CuedSegment):
            update["cue"] = merge_cues(group)
        combined = group[0].model_copy(update=update)
        return self.synthesize_segment(combined, voice, binding)

    def _post_json(self, path: str, payload: dict, timeout: float) -> tuple[np.ndarray, int, int]:
        t0 = time.perf_counter()
        try:
            resp = self.http.post(f"{self.url}{path}", json=payload, timeout=timeout)
        except httpx.HTTPError as e:
            raise TTSError(f"{self.engine_id} 服务连接失败（{self.url}）：{e}") from e
        if resp.status_code >= 400:
            raise TTSError(f"{self.engine_id} 合成失败（HTTP {resp.status_code}）：{resp.text[:300]}")
        x, sr = decode_audio(resp.content, resp.headers.get("content-type", ""))
        infer = resp.headers.get("x-infer-ms")
        return x, sr, int(float(infer)) if infer else int((time.perf_counter() - t0) * 1000)

    def timeout(self) -> float:
        return float(getattr(self.settings, "tts_request_timeout_s", 180.0))


class WorkerAdapter(EngineAdapter):
    """项目自带 worker（tts_workers/）的统一协议：POST /synthesize（JSON）→ WAV。"""

    def payload(self, seg: SpeechSegment, voice: VoiceRef, binding: TTSBinding) -> tuple[dict, bool, list[str]]:
        raise NotImplementedError

    def synthesize_segment(self, seg: SpeechSegment, voice: VoiceRef, binding: TTSBinding) -> SegmentAudio:
        payload, native_speed, dropped = self.payload(seg, voice, binding)
        payload["params"] = {**self.options.get("params", {}), **binding.engine_params}
        x, sr, infer = self._post_json("/synthesize", payload, self.timeout())
        shown = {k: v for k, v in payload.items() if k not in ("ref_text", "prompt_text")}
        return SegmentAudio(x, sr, infer, native_speed=native_speed, request=shown,
                            dropped=dropped + common_dropped(seg, self.caps))
