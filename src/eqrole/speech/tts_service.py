"""TTS 服务入口：引擎信息、TTS 绑定校验、按配音脚本渲染（适配器 + 后处理）。

渲染流程：适配器按引擎能力将导演段组成合成请求，保留组内自然停顿。
每组去首尾静音、重采样、按需变速、淡入淡出。然后按积分响度（LUFS）统一音量：通常整条一起归一，
只有明确要求耳语、压低声音的组单独放轻（见 levels.py）；最后加停顿拼接、限幅，输出 WAV。
不做任何静默回退：实例绑定了哪个引擎就只用哪个，引擎不可用直接报错。
"""

from __future__ import annotations

import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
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
from .engines.base import CuedSegment, EngineAdapter, common_dropped
from .engines.registry import EngineRegistry
from .levels import group_level, level_name
from .postprocess import (TARGET_LUFS, fade, gain_db, level_gains, loudness, peak_limit, resample_hq, silence,
                          time_stretch, to_mono, trim_silence)
from .prep.profiles import QA_CONTROL, QA_SOUNDS
from .supervisor import Supervisor

PART_GAP_MS = 450  # 整份合成（导出、短剧）时消息之间的间隔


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
        engines = [e for e in self.registry.engines.values() if include_dev or not e.dev]
        # 冷启动前各个 worker 的端口都可能超时，独立探测，避免首页逐个等待。
        with ThreadPoolExecutor(max_workers=8) as pool:
            statuses = list(pool.map(self.engine_status, (e.id for e in engines)))
        for e, status in zip(engines, statuses):
            w = self.registry.workers.get(e.worker) if e.worker else None
            caps = self.adapter(e.id).caps.summary()
            if caps["prep"] == "qwen_audio":
                caps.update(inline_controls=QA_CONTROL, inline_sounds=QA_SOUNDS)
            out.append({"id": e.id, "name": e.name, "adapter": e.adapter, "worker": e.worker, "license": e.license,
                        "description": e.description, "dev": e.dev, "caps": caps,
                        "voices": self.registry.voice_options(e.id), "status": status,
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
    @staticmethod
    def cued_segments(script: SpeechScript, engine_id: str, part: Optional[int] = None) -> tuple[list[CuedSegment], int]:
        """附上这个引擎的输入转换结果。转换属于别的引擎、或导演段已改动时不用。返回（段, 用上转换的段数）。"""
        cues = script.cues if script.cues and script.cues.engine == engine_id and \
            len(script.cues.items) == len(script.segments) else None
        out, used = [], 0
        for i, seg in enumerate(script.segments):
            if part is not None and seg.part != part:
                continue
            cue = cues.items[i] if cues else None
            if cue is not None and (cue.source_text != seg.text or not (cue.tagged_text or cue.instruction or
                                                                        cue.emo_weights)):
                cue = None
            used += cue is not None
            out.append(CuedSegment(**seg.model_dump(), cue=cue))
        return out, used

    def render(self, script: SpeechScript, binding: TTSBinding, part: Optional[int] = None) -> tuple[bytes, RenderInfo]:
        """合成整份脚本，或只合成第 part 条消息（多条回复逐条合成、边播边合成）。"""
        e = self.registry.engine(binding.engine)
        voice = self.registry.resolve_voice(e.id, binding.voice_id, require_ref=not e.dev)
        adapter = self.adapter(e.id)
        sr = self.settings.tts_output_sr
        segments, cued = self.cued_segments(script, e.id, part)
        if not segments:
            raise TTSError(f"配音脚本里没有第 {(part or 0) + 1} 条消息")
        audio: list[np.ndarray] = []  # 每次合成的音频（未调音量）
        plan: list[tuple[int, int, float]] = []  # (所属消息, 组后停顿 ms, 放轻程度 dB)
        segs: list[SegmentRender] = []
        dropped: list[str] = []
        infer_total = 0
        lease = self.supervisor.lifecycle if e.worker else nullcontext()
        with lease, self._locks[e.worker or e.id]:
            self.ensure_engine(e.id)
            for group in adapter.groups(segments, binding, manual=script.director == "user"):
                sa = adapter.synthesize_group(group, voice, binding)
                x = trim_silence(to_mono(sa.samples), sa.sr)
                x = resample_hq(x, sa.sr, sr)
                rate = binding.base_speed * group[0].speed
                if not sa.native_speed:
                    x = time_stretch(x, sr, rate)
                audio.append(fade(x, sr))
                plan.append((group[0].part, group[-1].pause_after_ms, group_level(group, binding.base_style)))
                segs.append(SegmentRender(text="".join(seg.text for seg in group), duration_s=round(len(x) / sr, 3), infer_ms=sa.infer_ms,
                                          native_speed=sa.native_speed, request=sa.request))
                dropped += [d for d in sa.dropped if d not in dropped]
                for seg in group[1:]:
                    dropped += [d for d in common_dropped(seg, adapter.caps) if d not in dropped]
                infer_total += sa.infer_ms
            if e.worker:
                self.supervisor.touch(e.worker)
        gains = level_gains(audio, [lv for _, _, lv in plan], sr)
        pieces: list[np.ndarray] = []
        quiet_notes: list[str] = []
        for k, (x, gain, (part_no, pause_ms, lv)) in enumerate(zip(audio, gains, plan)):
            if k and part_no != plan[k - 1][0]:
                pieces.append(silence(sr, PART_GAP_MS))  # 整份合成时，消息之间留一点间隔
            pieces += [gain_db(x, gain), silence(sr, pause_ms)]
            if lv < 0 and len(x):
                rel = round(loudness(x, sr) + gain - TARGET_LUFS, 1)
                segs[k].level_db = rel
                quiet_notes.append(f"第 {k + 1} 次合成按{level_name(lv)}处理，比正常轻 {-rel:g} dB")
        joined = np.concatenate(pieces) if pieces else np.zeros(0, np.float32)
        y = peak_limit(gain_db(joined, binding.volume_db), sr)
        duration = len(y) / sr
        info = RenderInfo(engine=e.id, voice_id=voice.id, sample_rate=sr, duration_s=round(duration, 3),
                          infer_ms=infer_total, rtf=round(infer_total / 1000 / duration, 3) if duration else 0.0,
                          segments=segs, dropped=dropped)
        if len(segs) < len(segments):
            info.notes.append(f"{len(segments)} 个导演段合为 {len(segs)} 次连续合成")
        info.notes += quiet_notes
        if adapter.caps.prep:
            info.notes.append(f"{cued}/{len(segments)} 段使用了配音输入转换（{adapter.caps.prep}）" if cued
                              else "没有可用的配音输入转换，按导演标注直接映射")
        return write_wav(y, sr), info
