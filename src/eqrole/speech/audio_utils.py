"""WAV 编解码、PCM 封装、重采样与拼接（只依赖 numpy + 标准库，不需要 ffmpeg）。"""

from __future__ import annotations

import io
import struct
import wave

import numpy as np


class AudioError(ValueError):
    pass


def read_wav(data: bytes) -> tuple[np.ndarray, int]:
    """解析 WAV → (float32 单声道 [-1, 1], 采样率)。支持 PCM 8/16/24/32 位与 IEEE float。"""
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise AudioError("不是有效的 WAV 文件")
    pos, fmt, pcm = 12, None, None
    while pos + 8 <= len(data):
        cid = data[pos:pos + 4]
        size = struct.unpack("<I", data[pos + 4:pos + 8])[0]
        body_end = min(pos + 8 + size, len(data))  # 流式 WAV 的 size 可能无效
        body = data[pos + 8:body_end]
        if cid == b"fmt ":
            audio_format, channels, sr, _, _, bits = struct.unpack("<HHIIHH", body[:16])
            if audio_format == 0xFFFE and len(body) >= 26:  # WAVE_FORMAT_EXTENSIBLE
                audio_format = struct.unpack("<H", body[24:26])[0]
            fmt = (audio_format, channels, sr, bits)
        elif cid == b"data":
            pcm = body
        pos = pos + 8 + size + (size & 1)
    if fmt is None or pcm is None:
        raise AudioError("WAV 缺少 fmt 或 data 块")
    audio_format, channels, sr, bits = fmt
    width = bits // 8
    pcm = pcm[: len(pcm) - len(pcm) % (width * channels)]
    if audio_format == 1:
        if bits == 16:
            x = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        elif bits == 32:
            x = np.frombuffer(pcm, dtype="<i4").astype(np.float32) / 2147483648.0
        elif bits == 8:
            x = (np.frombuffer(pcm, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif bits == 24:
            b = np.frombuffer(pcm, dtype=np.uint8).reshape(-1, 3)
            v = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16))
            v = np.where(v >= 1 << 23, v - (1 << 24), v)
            x = v.astype(np.float32) / float(1 << 23)
        else:
            raise AudioError(f"不支持的 PCM 位深：{bits}")
    elif audio_format == 3:
        dtype = "<f4" if bits == 32 else "<f8"
        x = np.frombuffer(pcm, dtype=dtype).astype(np.float32)
    else:
        raise AudioError(f"不支持的 WAV 编码格式：{audio_format}")
    if channels > 1:
        x = x.reshape(-1, channels).mean(axis=1)
    return np.clip(x, -1.0, 1.0), int(sr)


def pcm16_to_wav(pcm: bytes, sample_rate: int, channels: int = 1) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm)
    return buf.getvalue()


def write_wav(samples: np.ndarray, sample_rate: int) -> bytes:
    x = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    return pcm16_to_wav((x * 32767.0).astype("<i2").tobytes(), sample_rate)


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """线性插值重采样（语音分析与拼接足够用）。"""
    if sr_in == sr_out or len(x) == 0:
        return np.asarray(x, dtype=np.float32)
    n_out = max(1, int(round(len(x) * sr_out / sr_in)))
    t_in = np.arange(len(x)) / sr_in
    t_out = np.arange(n_out) / sr_out
    return np.interp(t_out, t_in, x).astype(np.float32)


def concat(segments: list[tuple[np.ndarray, int]], sample_rate: int, gap_s: float = 0.4) -> np.ndarray:
    gap = np.zeros(int(gap_s * sample_rate), dtype=np.float32)
    parts: list[np.ndarray] = []
    for i, (x, sr) in enumerate(segments):
        if i:
            parts.append(gap)
        parts.append(resample(x, sr, sample_rate))
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
