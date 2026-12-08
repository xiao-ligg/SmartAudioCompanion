"""TTS 客观指标：字错误率（ASR 转写回来与原文比较）、实际语速、时长。"""

from __future__ import annotations

import re

_PUNCT = re.compile(r"[\s\W_]+", re.UNICODE)
_CN_NUM = str.maketrans("０１２３４５６７８９", "0123456789")


def normalize_text(text: str) -> str:
    return _PUNCT.sub("", (text or "").translate(_CN_NUM).lower())


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(reference: str, hypothesis: str) -> float:
    """字错误率：去掉标点空白后按字符计算编辑距离 / 参考长度。"""
    ref, hyp = normalize_text(reference), normalize_text(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return round(edit_distance(ref, hyp) / len(ref), 4)


def chars_per_second(text: str, duration_s: float) -> float:
    n = len(normalize_text(text))
    return round(n / duration_s, 2) if duration_s > 0 else 0.0
