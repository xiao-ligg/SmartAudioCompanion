"""语音组件的接口定义与工厂。

- ASRProvider：语音 → 文本（+ 可选情绪标签、语种）
- SERProvider：语音 → 情绪概率分布（只作声学线索）
TTS 不在这里：见 speech/engines（本地多引擎适配器）与 speech/tts_service.py。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Protocol

from ..config import Settings
from ..schemas import EmotionScore

log = logging.getLogger(__name__)


class SpeechError(RuntimeError):
    pass


class ASRError(SpeechError):
    pass


class TTSError(SpeechError):
    pass


class SERError(SpeechError):
    pass


@dataclass
class ASRResult:
    text: str
    emotion: Optional[str] = None
    language: Optional[str] = None
    raw: dict = field(default_factory=dict)


@dataclass
class SERResult:
    scores: list[EmotionScore]  # 按概率降序
    model: str = ""


class ASRProvider(Protocol):
    name: str

    def transcribe(self, wav: bytes, context: str = "") -> ASRResult: ...


class SERProvider(Protocol):
    name: str

    def predict_file(self, wav_path: Path) -> SERResult: ...


def build_asr(settings: Settings) -> ASRProvider:
    from .asr_qwen import QwenASR

    return QwenASR(settings)


def build_ser(settings: Settings) -> Optional[SERProvider]:
    if settings.ser_provider == "none":
        return None
    from .ser_emotion2vec import Emotion2VecSER

    return Emotion2VecSER(settings.ser_model, settings.ser_device, cache_dir=settings.modelscope_cache or None)
