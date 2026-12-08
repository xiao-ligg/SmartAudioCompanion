"""音频后处理：把各引擎、各分段的合成结果整理成统一的输出。

引擎不原生支持的语速、停顿在这里实现，保证不同引擎可以公平比较：
去首尾静音 → 高质量重采样（多相滤波）→ 响度归一（RMS）→ 变速不变调（WSOLA）→ 淡入淡出 → 插入停顿
→ 拼接 → 音量增益 → 峰值限制。
"""

from __future__ import annotations

from math import gcd

import numpy as np
from scipy.signal import correlate, resample_poly

TARGET_RMS_DBFS = -20.0
PEAK_CEILING_DBFS = -1.0
FADE_MS = 8


def to_mono(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1 if x.shape[1] < x.shape[0] else 0)
    return x.astype(np.float32)


def resample_hq(x: np.ndarray, sr_from: int, sr_to: int) -> np.ndarray:
    if sr_from == sr_to or len(x) == 0:
        return x.astype(np.float32)
    g = gcd(int(sr_from), int(sr_to))
    return resample_poly(x, sr_to // g, sr_from // g).astype(np.float32)


def _frame_db(x: np.ndarray, frame: int) -> np.ndarray:
    n = len(x) // frame
    if n == 0:
        return np.array([20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9)]) if len(x) else np.array([-120.0])
    fr = x[: n * frame].reshape(n, frame)
    return 20 * np.log10(np.sqrt(np.mean(fr ** 2, axis=1)) + 1e-9)


def trim_silence(x: np.ndarray, sr: int, rel_db: float = 35.0, floor_db: float = -55.0,
                 keep_ms: int = 30) -> np.ndarray:
    """去掉首尾静音：阈值 = max(峰值帧能量 - rel_db, floor_db)，两端各留 keep_ms。"""
    if len(x) == 0:
        return x
    frame = max(1, int(sr * 0.01))
    db = _frame_db(x, frame)
    thresh = max(float(db.max()) - rel_db, floor_db)
    voiced = np.where(db > thresh)[0]
    if len(voiced) == 0:
        return x
    keep = int(sr * keep_ms / 1000)
    start = max(0, voiced[0] * frame - keep)
    end = min(len(x), (voiced[-1] + 1) * frame + keep)
    return x[start:end]


def rms_dbfs(x: np.ndarray) -> float:
    return float(20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9)) if len(x) else -120.0


def rms_normalize(x: np.ndarray, target_dbfs: float = TARGET_RMS_DBFS) -> np.ndarray:
    if len(x) == 0:
        return x
    cur = rms_dbfs(x)
    if cur < -80:
        return x
    return (x * 10 ** ((target_dbfs - cur) / 20)).astype(np.float32)


def gain_db(x: np.ndarray, db: float) -> np.ndarray:
    return x if abs(db) < 1e-6 else (x * 10 ** (db / 20)).astype(np.float32)


def peak_limit(x: np.ndarray, ceiling_dbfs: float = PEAK_CEILING_DBFS) -> np.ndarray:
    ceiling = 10 ** (ceiling_dbfs / 20)
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    return (x * (ceiling / peak)).astype(np.float32) if peak > ceiling else x


def fade(x: np.ndarray, sr: int, ms: int = FADE_MS) -> np.ndarray:
    n = min(len(x) // 2, int(sr * ms / 1000))
    if n <= 0:
        return x
    y = x.copy()
    ramp = np.linspace(0, 1, n, dtype=np.float32)
    y[:n] *= ramp
    y[-n:] *= ramp[::-1]
    return y


def silence(sr: int, ms: int) -> np.ndarray:
    return np.zeros(int(sr * max(0, ms) / 1000), dtype=np.float32)


def time_stretch(x: np.ndarray, sr: int, rate: float) -> np.ndarray:
    """WSOLA 变速不变调。rate > 1 变快（变短），rate < 1 变慢。"""
    if len(x) == 0 or abs(rate - 1.0) < 0.01:
        return x
    frame = int(sr * 0.04)  # 40ms
    hop_out = frame // 2
    hop_in = hop_out * rate
    tol = int(sr * 0.012)  # 搜索范围 ±12ms
    if len(x) < frame + 2 * tol + 1:
        return x
    win = np.hanning(frame).astype(np.float32)
    out_len = int(len(x) / rate)
    n_frames = int((len(x) - frame - tol) / hop_in)
    y = np.zeros(n_frames * hop_out + frame, dtype=np.float32)
    wsum = np.zeros_like(y)
    prev = 0
    for k in range(n_frames):
        target = int(k * hop_in)
        if k == 0:
            pos = 0
        else:
            nat = prev + hop_out  # 上一帧在输入里的自然延续
            ref = x[nat: nat + frame]
            lo, hi = max(0, target - tol), min(len(x) - frame, target + tol)
            if hi <= lo or len(ref) < frame:
                pos = min(max(0, target), len(x) - frame)
            else:
                region = x[lo: hi + frame]
                corr = correlate(region, ref, mode="valid", method="fft")
                pos = lo + int(np.argmax(corr))
        o = k * hop_out
        y[o: o + frame] += x[pos: pos + frame] * win
        wsum[o: o + frame] += win
        prev = pos
    y = y / np.maximum(wsum, 1e-3)
    if len(y) >= out_len:
        return y[:out_len].astype(np.float32)
    return np.concatenate([y, np.zeros(out_len - len(y), dtype=np.float32)])


def concat_segments(pieces: list[tuple[np.ndarray, int]]) -> np.ndarray:
    """pieces: [(音频, 段后停顿 ms)]，音频已是同一采样率。"""
    return np.concatenate([np.concatenate([a, b]) for a, b in pieces]) if pieces else np.zeros(0, np.float32)
