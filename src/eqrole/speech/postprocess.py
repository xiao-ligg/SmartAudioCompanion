"""音频后处理：把各引擎、各次合成的结果整理成统一的输出。

每次合成（一组导演段）：去首尾静音 → 高质量重采样（多相滤波）→ 变速不变调（WSOLA，引擎不支持原生语速时）
→ 淡入淡出。
整条消息：按 ITU-R BS.1770 积分响度（LUFS）算出各组增益（level_gains）→ 插入停顿后拼接
→ 实例音量增益 → 前瞻限幅（只压超限的瞬时峰，不整体缩小）。
"""

from __future__ import annotations

from math import gcd, pi, tan

import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.signal import convolve, correlate, lfilter, resample_poly

TARGET_LUFS = -19.5  # 与原来的 RMS -20 dBFS 听感相当（服务器上的实际语音在 -19.1 ~ -20.3 LUFS）
SILENT_LUFS = -70.0  # BS.1770 的绝对门限；更轻的当作无声
QUIET_BELOW_DB, QUIET_ABOVE_DB = 3.0, 1.0  # 放轻的组允许比目标再轻 3 dB、最多重 1 dB，超出才单独调整
PEAK_CEILING_DBFS = -1.0
LIMIT_HALF_WINDOW_MS = 10  # 限幅时峰值前后各压多长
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


def k_weight(x: np.ndarray, sr: int) -> np.ndarray:
    """BS.1770 的 K 计权（高架 + 高通两级）。系数按采样率现算（与 libebur128 相同的公式），48 kHz 时即标准系数。"""
    f0, g, q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    k = tan(pi * f0 / sr)
    vh = 10 ** (g / 20)
    vb = vh ** 0.4996667741545416
    a0 = 1 + k / q + k * k
    shelf_b = [(vh + vb * k / q + k * k) / a0, 2 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0]
    shelf_a = [1.0, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0]
    f0, q = 38.13547087602444, 0.5003270373238773
    k = tan(pi * f0 / sr)
    a0 = 1 + k / q + k * k
    hp_a = [1.0, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0]
    return lfilter([1.0, -2.0, 1.0], hp_a, lfilter(shelf_b, shelf_a, np.asarray(x, dtype=np.float64)))


def loudness(x: np.ndarray, sr: int) -> float:
    """单声道积分响度（LUFS）：K 计权，400 ms 块、75% 重叠，-70 LUFS 绝对门限加 -10 LU 相对门限。
    门限会去掉停顿和静音，所以句间留白多少不影响结果。短于一个块时按整段算。"""
    if len(x) == 0:
        return SILENT_LUFS
    y2 = k_weight(x, sr) ** 2
    block, hop = int(0.4 * sr), int(0.1 * sr)
    if len(y2) < block:
        z = np.array([y2.mean()])
    else:
        cs = np.concatenate([[0.0], np.cumsum(y2)])
        starts = np.arange(0, len(y2) - block + 1, hop)
        z = (cs[starts + block] - cs[starts]) / block
    lv = -0.691 + 10 * np.log10(z + 1e-12)
    z = z[lv > SILENT_LUFS]
    if not len(z):
        return SILENT_LUFS
    rel = -0.691 + 10 * np.log10(z.mean()) - 10
    z = z[-0.691 + 10 * np.log10(z) > rel]
    return float(-0.691 + 10 * np.log10(z.mean()))


def level_gains(pieces: list[np.ndarray], offsets: list[float], sr: int,
                target: float = TARGET_LUFS) -> list[float]:
    """各组的增益（dB）。offsets 是各组相对正常响度的目标（0 = 正常，负数 = 需要明显放轻，见 levels.py）。

    全是正常的组时（绝大多数情况）：整条一起归一到 target，组间的轻重起伏原样保留。
    有放轻的组时：正常的组仍一起归一到 target；放轻的组跟着同一增益，只有引擎没放轻到位
    （比目标重 1 dB 以上）或放得太轻（比目标轻 3 dB 以上）时才单独调整。整条都放轻时，整条一起归一到放轻后的目标。
    """
    if not pieces:
        return []
    quiet = [i for i, o in enumerate(offsets) if o < 0]
    normal = [i for i in range(len(pieces)) if i not in quiet]
    ref, base = (normal, target) if normal else (quiet, target + max(offsets[i] for i in quiet))
    level = loudness(np.concatenate([pieces[i] for i in ref]), sr)
    g = 0.0 if level <= SILENT_LUFS else base - level
    gains = [g] * len(pieces)
    for i in quiet:
        own = loudness(pieces[i], sr)
        if own <= SILENT_LUFS:
            continue
        got, want = own + g, target + offsets[i]
        if got > want + QUIET_ABOVE_DB:
            gains[i] += want - got
        elif got < want - QUIET_BELOW_DB:
            gains[i] += want - QUIET_BELOW_DB - got
    return gains


def gain_db(x: np.ndarray, db: float) -> np.ndarray:
    return x if abs(db) < 1e-6 else (x * 10 ** (db / 20)).astype(np.float32)


def peak_limit(x: np.ndarray, sr: int, ceiling_dbfs: float = PEAK_CEILING_DBFS) -> np.ndarray:
    """前瞻限幅：只压低超限峰值前后约 20 ms，其余部分不动。

    不能整条等比缩小：实测约六分之一的消息有个别瞬时峰（爆破音、笑声）超过 -1 dBFS，
    整条缩小会让这些消息比别的轻 2 dB 左右。做法是对每个样本所需的衰减取滑动最大值，
    再用不长于该窗口的 Hann 窗平滑，这样峰值处的衰减一定够、增益变化又是平滑的。
    """
    ceiling = 10 ** (ceiling_dbfs / 20)
    a = np.abs(x)
    if not len(x) or float(a.max()) <= ceiling:
        return x
    att = 1.0 - np.minimum(1.0, ceiling / np.maximum(a, 1e-9))
    win = 2 * int(sr * LIMIT_HALF_WINDOW_MS / 1000) + 1
    att = maximum_filter1d(att, size=win, mode="constant", cval=0.0)
    h = np.hanning(win)
    att = convolve(att, h / h.sum(), mode="same", method="direct")
    return np.clip(x * (1.0 - att), -ceiling, ceiling).astype(np.float32)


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
