"""韵律特征：时长、有声时长、语速、能量、停顿比例。只描述声学现象。"""

from __future__ import annotations

import re
from typing import Optional

import numpy as np

from ..schemas import Prosody

_CJK = re.compile(r"[一-鿿]")
_WORD = re.compile(r"[A-Za-z]+")


def count_units(text: str) -> int:
    """中文按字、英文按词计数。"""
    return len(_CJK.findall(text)) + len(_WORD.findall(text))


def prosody_features(x: np.ndarray, sr: int, text: Optional[str] = None) -> Prosody:
    x = np.asarray(x, dtype=np.float32)
    duration = len(x) / sr if sr else 0.0
    frame, hop = int(0.025 * sr), int(0.010 * sr)
    if len(x) < frame + hop:
        return Prosody(duration_s=round(duration, 2))

    n = 1 + (len(x) - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    rms = np.sqrt((x[idx] ** 2).mean(axis=1)) + 1e-10
    db = 20 * np.log10(rms)

    threshold = max(float(np.percentile(db, 95)) - 25.0, -55.0)
    speech = db > threshold
    if not speech.any():
        return Prosody(duration_s=round(duration, 2), energy_db=round(float(db.mean()), 1))

    first = int(np.argmax(speech))
    last = len(speech) - 1 - int(np.argmax(speech[::-1]))
    region = speech[first:last + 1]
    voiced_s = (last - first + 1) * hop / sr
    pause_ratio = float(1.0 - region.mean())
    energy_db = float(db[speech].mean())

    rate = None
    if text and voiced_s >= 0.3:
        units = count_units(text)
        rate = units / voiced_s if units else None

    return Prosody(
        duration_s=round(duration, 2),
        voiced_s=round(voiced_s, 2),
        speech_rate_cps=round(rate, 2) if rate else None,
        energy_db=round(energy_db, 1),
        pause_ratio=round(pause_ratio, 2),
    )
