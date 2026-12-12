"""判断哪些段需要明显放轻（响度区别处理）。

响度归一默认把每条消息拉到同一响度，前后几条听起来一样大。只有导演或配音输入转换明确要求耳语、
压低声音时才区别处理：这类读法本来就比正常说话轻得多，归一后和正常一样响会很突兀。
“轻声”“温柔”“soft tone”这类常见的柔和语气照常处理（陪伴对话里很常用，不需要拉开音量）。
实例的基础风格本身就是耳语时，耳语就是这个角色的常态，只按超出常态的部分区别处理。

信号来源（取最强的一个）：导演段的 style（与引擎无关，引擎不会耳语时音量是唯一的表达方式）、
输入转换给的 instruction，以及标签版正文里的耳语 / 压低声音标签（标签只管它后面的文字，
所以按被覆盖的字数算，超过一半才算这一段放轻）。
"""

from __future__ import annotations

import re
from collections import defaultdict

from ..schemas import SpeechSegment
from .engines.base import cue_of
from .prep.profiles import FISH_SOUNDS, QA_SOUNDS, TAG

WHISPER_DB, LOW_DB = -6.0, -4.0
LEVEL_NAMES = {WHISPER_DB: "耳语", LOW_DB: "压低声音"}
WORDS = ((WHISPER_DB, re.compile(r"耳语|悄悄|悄声|气声|气音|whisper", re.I)),
         (LOW_DB, re.compile(r"压低(?:了)?(?:声音|嗓音|嗓子|音量)|小声|低声|低语|low voice", re.I)))
NEGATION = re.compile(r"不|别|勿|无需|无须|避免|\bno\b|\bnot\b|n't", re.I)
TAG_LEVELS = {"whispering": WHISPER_DB, "whisper": WHISPER_DB, "whispers": WHISPER_DB, "low voice": LOW_DB}
# 这些标签不改变说话方式（声音、强调、停顿），其余的语气 / 情绪标签会结束前面的耳语
NEUTRAL_TAGS = FISH_SOUNDS | set(QA_SOUNDS) | {"emphasis", "short pause", "pause", "chuckle"}
QUIET_SHARE = 0.6  # 一组里放轻的文字至少占这么多，整组才按放轻处理


def _plain_len(text: str) -> int:
    return len(re.sub(r"\s+", "", text or ""))


def _tag_name(tag: str) -> str:
    tag = tag.strip().lower()
    for m in ("slightly ", "very "):
        if tag.startswith(m):
            tag = tag[len(m):]
    return tag


def word_level(text: str) -> float:
    """风格描述 / 指令里明确要求的放轻程度（0 = 不放轻）。“不要耳语”这类否定不算。"""
    best = 0.0
    for db, pattern in WORDS:
        for m in pattern.finditer(text or ""):
            if not NEGATION.search(text[max(0, m.start() - 4):m.start()]):
                best = min(best, db)
    return best


def tag_level(tagged: str) -> float:
    """标签版正文里被耳语 / 压低声音标签覆盖的文字超过一半时，返回对应的放轻程度。"""
    chars: dict[float, int] = defaultdict(int)
    level, cluster, pos = 0.0, [], 0
    for m in [*TAG.finditer(tagged or ""), None]:
        text = (tagged or "")[pos:m.start() if m else len(tagged or "")]
        if text.strip():
            if cluster:  # 紧挨着的一串标签一起决定后面文字的读法
                quiet = [TAG_LEVELS[t] for t in cluster if t in TAG_LEVELS]
                if quiet:
                    level = min(quiet)
                elif any(t not in NEUTRAL_TAGS for t in cluster):
                    level = 0.0
                cluster = []
            chars[level] += _plain_len(text)
        if m:
            cluster.append(_tag_name(m.group(1)))
            pos = m.end()
    total = sum(chars.values())
    quiet = {lv: n for lv, n in chars.items() if lv < 0}
    if not total or sum(quiet.values()) * 2 < total:
        return 0.0
    return min(quiet, key=lambda lv: (-quiet[lv], lv))


def segment_level(seg: SpeechSegment, base_style: str = "") -> float:
    cue = cue_of(seg)
    level = min(word_level(seg.style), word_level(cue.instruction or "") if cue else 0.0,
                tag_level(cue.tagged_text or "") if cue else 0.0)
    if level >= 0:
        return 0.0
    return min(0.0, level - word_level(base_style))  # 只算超出角色常态的部分


def group_level(group: list[SpeechSegment], base_style: str = "") -> float:
    """一次合成（一组导演段）的放轻程度：放轻的文字占 60% 以上才算，取占比最多的那种。"""
    chars: dict[float, int] = defaultdict(int)
    for seg in group:
        chars[segment_level(seg, base_style)] += max(1, _plain_len(seg.text))
    total = sum(chars.values())
    quiet = {lv: n for lv, n in chars.items() if lv < 0}
    if not quiet or sum(quiet.values()) < QUIET_SHARE * total:
        return 0.0
    return min(quiet, key=lambda lv: (-quiet[lv], lv))


def level_name(db: float) -> str:
    return LEVEL_NAMES.get(db, "放轻")
