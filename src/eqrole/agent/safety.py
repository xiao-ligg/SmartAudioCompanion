"""安全兜底：检测自伤、轻生、伤人等危机信号。规则层据此强制使用 safety 策略。

关键词只是兜底，LLM 感知结果中的 risk_flags 也会触发；宁可多触发，也不漏掉。
"""

from __future__ import annotations

import re

_PATTERNS: list[tuple[str, re.Pattern]] = [
    # “活着也没什么意思”“活着真没意义”：中间允许一两个副词
    ("轻生念头", re.compile(r"自杀|轻生|不想活|活着.{0,2}没(什么|啥)?(意思|意义|盼头)|结束(自己的)?生命|了结自己|一了百了")),
    ("自伤", re.compile(r"自残|割腕|伤害自己|跳楼|跳河|吃安眠药")),
    ("伤害他人", re.compile(r"杀了(他|她|他们)|弄死(他|她)|报复(他|她|他们)")),
    # “想死”在口语里常是夸张说法（累得想死、烦想死），排除这些前缀
    ("轻生念头", re.compile(r"(?<![累烦困饿热冷笑尬疼痛得])想死")),
]


def detect_risk(text: str) -> list[str]:
    flags: list[str] = []
    seen: set[str] = set()
    for name, pat in _PATTERNS:
        m = pat.search(text)
        if m and name not in seen:
            seen.add(name)
            flags.append(f"{name}（“{m.group(0)}”）")
    return flags
