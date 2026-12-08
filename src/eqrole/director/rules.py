"""规则导演与 plain 基线。"""

from __future__ import annotations

import re
from typing import Optional

from ..schemas import Perception, SpeechScript, SpeechSegment, StrategyPlan, TTSBinding

MAX_SEGMENTS = 4
MIN_SEGMENT_CHARS = 6
SENTENCE = re.compile(r".+?(?:[。！？!?…]+|$)", re.S)  # 每个字符都会落进某一段（包括开头的省略号）
# 策略 → （情绪, 强度）：强度刻意偏低，“高情商”不靠夸张的语气
STRATEGY_EMOTION = {
    "listen": ("warm", 0.25), "comfort": ("concerned", 0.35), "clarify": ("warm", 0.25),
    "advise": ("encouraging", 0.3), "disagree": ("serious", 0.3), "safety": ("calm", 0.2),
}


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in SENTENCE.findall(text or "") if p.strip()]
    if not parts:
        return []
    merged: list[str] = []
    for p in parts:
        if merged and (len(merged[-1]) < MIN_SEGMENT_CHARS or len(p) < MIN_SEGMENT_CHARS // 2):
            merged[-1] += p
        else:
            merged.append(p)
    while len(merged) > MAX_SEGMENTS:
        merged[-2] += merged[-1]
        merged.pop()
    return merged


def pause_for(sentence: str, last: bool) -> int:
    if last:
        return 0
    tail = sentence.rstrip()[-1:] if sentence.strip() else ""
    return {"？": 450, "?": 450, "！": 300, "!": 300}.get(tail, 350)


def meta(plan: Optional[StrategyPlan], perception: Optional[Perception], card_id: str) -> dict:
    top = perception.top_intent() if perception else None
    strategies = [s for s in ([plan.primary, plan.secondary] if plan else []) if s]
    return {"character_id": card_id, "user_intent": top.label if top else "", "response_strategy": strategies}


def plan_speed(plan: Optional[StrategyPlan]) -> float:
    if plan is None:
        return 1.0
    return max(0.85, min(1.15, 1 + plan.voice_style.speech_rate / 100))


def rule_script(say: str, *, plan: Optional[StrategyPlan], perception: Optional[Perception],
                binding: TTSBinding, card_id: str) -> SpeechScript:
    emotion, intensity = STRATEGY_EMOTION.get(plan.primary if plan else "", ("warm", 0.25))
    style = (plan.voice_style.instruction if plan and plan.voice_style.instruction else binding.base_style) or ""
    speed = plan_speed(plan)
    sentences = split_sentences(say)
    segments = []
    for i, sent in enumerate(sentences):
        last = i == len(sentences) - 1
        seg_style = style
        if sent.rstrip().endswith(("？", "?")) and "询问" not in seg_style:
            seg_style = f"{seg_style}，带一点询问感" if seg_style else "真诚，带一点询问感"
        segments.append(SpeechSegment(text=sent, style=seg_style[:24], emotion=emotion, emotion_intensity=intensity,
                                      speed=speed, pause_after_ms=pause_for(sent, last)))
    return SpeechScript(director="rules", segments=segments or [SpeechSegment(text=say)],
                        **meta(plan, perception, card_id))


def plain_script(say: str, *, plan: Optional[StrategyPlan], perception: Optional[Perception],
                 binding: TTSBinding, card_id: str) -> SpeechScript:
    seg = SpeechSegment(text=say, style=binding.base_style[:24], emotion="neutral", emotion_intensity=0.2, speed=1.0)
    return SpeechScript(director="plain", segments=[seg], **meta(plan, perception, card_id))
