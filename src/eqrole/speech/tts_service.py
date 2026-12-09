"""TTS 服务入口：引擎信息、TTS 绑定校验、按配音脚本渲染（适配器 + 后处理）。

渲染流程：确保 worker 在运行 → 逐段调用适配器 → 每段去静音、重采样、（必要时）变速、响度归一、淡入淡出
→ 插入段后停顿 → 拼接 → 音量增益 → 峰值限制 → 统一采样率的 WAV。
不做任何静默回退：实例绑定了哪个引擎就只用哪个，引擎不可用直接报错。
"""

from __future__ import annotations

import threading
from collections import defaultdict
from contextlib import nullcontext
from typing import Optional

import httpx
import numpy as np

from ..config import Settings
from ..guard.voice import sanitize_voice_instruction
from ..schemas import RenderInfo, SegmentRender, SpeechScript, TTSBinding
from .audio_utils import write_wav
from .base import TTSError
from .engines.adapters import ADAPTERS
from .engines.base import EngineAdapter
from .engines.registry import EngineRegistry
from .postprocess import (fade, gain_db, peak_limit, resample_hq, rms_normalize, silence, time_stretch, to_mono,
                          trim_silence)
from .supervisor import Supervisor


class TTSService:
    def __init__(self, settings: Settings, http: Optional[httpx.Client] = None,
                 registry: Optional[EngineRegistry] = None):
        self.settings = settings
        self.http = http or httpx.Client(timeout=settings.tts_request_timeout_s)
        self.registry = registry or EngineRegistry(settings.tts_engines_file, settings.voice_library_file)
        self.supervisor = Supervisor(self.registry, settings, self.http)
        self._adapters: dict[str, EngineAdapter] = {}
        self._locks: dict[str, threading.Lock] = defaultdict(threading.Lock)

    # ------------------------------------------------------------ 引擎
    def adapter(self, engine_id: str) -> EngineAdapter:
        if engine_id not in self._adapters:
            e = self.registry.engine(engine_id)
            cls = ADAPTERS.get(e.adapter)
            if cls is None:
                raise TTSError(f"引擎 {engine_id} 的适配器类型未知：{e.adapter}")
            url = self.registry.workers[e.worker].url if e.worker else None
            self._adapters[engine_id] = cls(engine_id, e.options, url, self.http, self.settings)
        return self._adapters[engine_id]

    def engine_status(self, engine_id: str) -> str:
        e = self.registry.engine(engine_id)
        if e.worker:
            return self.supervisor.status(e.worker)
        if e.adapter == "qwen_cloud":
            return "running" if self.settings.dashscope_api_key else "unavailable"
        return "running"

    def engines_info(self, include_dev: Optional[bool] = None) -> list[dict]:
        include_dev = self.settings.tts_show_dev_engines if include_dev is None else include_dev
        out = []
        for e in self.registry.engines.values():
            if e.dev and not include_dev:
                continue
            w = self.registry.workers.get(e.worker) if e.worker else None
            out.append({"id": e.id, "name": e.name, "adapter": e.adapter, "worker": e.worker, "license": e.license,
                        "description": e.description, "dev": e.dev, "caps": self.adapter(e.id).caps.summary(),
                        "voices": self.registry.voice_options(e.id), "status": self.engine_status(e.id),
                        "managed": bool(w and w.managed), "vram_gb": w.vram_gb if w else 0,
                        "url": w.url if w else None})
        return out

    def ensure_engine(self, engine_id: str) -> None:
        e = self.registry.engine(engine_id)
        if e.worker:
            self.supervisor.ensure(e.worker)
        elif e.adapter == "qwen_cloud" and not self.settings.dashscope_api_key:
            raise TTSError("未配置 DASHSCOPE_API_KEY，无法使用千问云端 TTS。")

    def stop_engine(self, engine_id: str) -> bool:
        e = self.registry.engine(engine_id)
        return self.supervisor.stop(e.worker) if e.worker else False

    def validate_binding(self, binding: TTSBinding) -> TTSBinding:
        e = self.registry.engine(binding.engine)
        self.registry.resolve_voice(e.id, binding.voice_id, require_ref=not e.dev)
        b = binding.model_copy(deep=True)
        b.base_style, _ = sanitize_voice_instruction(b.base_style, max_len=40)
        return b

    # ------------------------------------------------------------ 渲染
    def render(self, script: SpeechScript, binding: TTSBinding) -> tuple[bytes, RenderInfo]:
        e = self.registry.engine(binding.engine)
        voice = self.registry.resolve_voice(e.id, binding.voice_id, require_ref=not e.dev)
        adapter = self.adapter(e.id)
        sr = self.settings.tts_output_sr
        pieces: list[np.ndarray] = []
        segs: list[SegmentRender] = []
        dropped: list[str] = []
        infer_total = 0
        lease = self.supervisor.lifecycle if e.worker else nullcontext()
        with lease, self._locks[e.worker or e.id]:
            self.ensure_engine(e.id)
            for seg in script.segments:
                sa = adapter.synthesize_segment(seg, voice, binding)
                x = trim_silence(to_mono(sa.samples), sa.sr)
                x = resample_hq(x, sa.sr, sr)
                rate = binding.base_speed * seg.speed
                if not sa.native_speed:
                    x = time_stretch(x, sr, rate)
                x = fade(rms_normalize(x), sr)
                pieces += [x, silence(sr, seg.pause_after_ms)]
                segs.append(SegmentRender(text=seg.text, duration_s=round(len(x) / sr, 3), infer_ms=sa.infer_ms,
                                          native_speed=sa.native_speed, request=sa.request))
                dropped += [d for d in sa.dropped if d not in dropped]
                infer_total += sa.infer_ms
            if e.worker:
                self.supervisor.touch(e.worker)
        y = peak_limit(gain_db(np.concatenate(pieces) if pieces else np.zeros(0, np.float32), binding.volume_db))
        duration = len(y) / sr
        info = RenderInfo(engine=e.id, voice_id=voice.id, sample_rate=sr, duration_s=round(duration, 3),
                          infer_ms=infer_total, rtf=round(infer_total / 1000 / duration, 3) if duration else 0.0,
                          segments=segs, dropped=dropped)
        return write_wav(y, sr), info
