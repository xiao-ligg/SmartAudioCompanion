"""TTS 引擎适配器：把与引擎无关的配音脚本（SpeechSegment）映射成各引擎能接受的输入。

每个适配器声明自己的能力（EngineCaps）；不支持的功能（例如非语言声音）记入 dropped，
语速、停顿在引擎不支持时由后处理实现（见 speech/postprocess.py）。
"""

from .base import EngineAdapter, EngineCaps, SegmentAudio, VoiceRef  # noqa: F401
from .registry import EngineRegistry, VoiceLibrary  # noqa: F401
