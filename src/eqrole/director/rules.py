"""规则导演与整句配音；多条回复的切句与编号。"""

from __future__ import annotations

import re
from typing import Optional, Sequence, Union

from ..schemas import Perception, ReplyPart, SpeechScript, SpeechSegment, StrategyPlan, TTSBinding

MAX_SEGMENTS = 4  # 每条消息最多几段（用户手改脚本时的上限）
MAX_AUTO_GROUPS = 2  # 自动导演每条消息最多分几组
MIN_SEGMENT_CHARS = 6
SENTENCE = re.compile(r".+?(?:[。！？!?…]+[”’」』）)\"']*|$)", re.S)  # 每个字符都会落进某一句（包括开头的省略号）
# 策略 → （情绪, 强度）：强度刻意偏低，“高情商”不靠夸张的语气
STRATEGY_EMOTION = {
    "listen": ("warm", 0.25), "comfort": ("concerned", 0.35), "clarify": ("warm", 0.25),
    "advise": ("encouraging", 0.3), "disagree": ("serious", 0.3), "safety": ("calm", 0.2),
}

Replies = Union[str, Sequence[ReplyPart], Sequence[str]]


def as_parts(say: Replies) -> list[ReplyPart]:
    """str（一条）、字符串列表或 ReplyPart 列表都统一成 ReplyPart 列表。"""
    if isinstance(say, str):
        return [ReplyPart(say=say)]
    return [p if isinstance(p, ReplyPart) else ReplyPart(say=str(p)) for p in say]


def sentences(text: str) -> list[str]:
    """按句末标点切句，不丢字（空白跟着前一句）。"""
    out: list[str] = []
    for m in SENTENCE.finditer(text or ""):
        piece = m.group(0)
        if not piece:
            continue
        if out and not piece.strip():
            out[-1] += piece
        elif piece.strip():
            out.append(piece)
    return out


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


def meta(plan: Optional[StrategyPlan], perception: Optional[Perception], card_id: str) -> dict:
    top = perception.top_intent() if perception else None
    strategies = [s for s in ([plan.primary, plan.secondary] if plan else []) if s]
    return {"character_id": card_id, "user_intent": top.label if top else "", "response_strategy": strategies}


def plan_speed(plan: Optional[StrategyPlan]) -> float:
    if plan is None:
        return 1.0
    return max(0.85, min(1.15, 1 + plan.voice_style.speech_rate / 100))


def rule_script(say: Replies, *, plan: Optional[StrategyPlan], perception: Optional[Perception],
                binding: TTSBinding, card_id: str) -> SpeechScript:
    """每条消息一段：情绪按这条消息的目的（没有就按本轮主策略）查表。保留原标点，由引擎一次读完。"""
    style = (plan.voice_style.instruction if plan and plan.voice_style.instruction else binding.base_style) or ""
    speed = plan_speed(plan)
    segments = []
    for i, part in enumerate(as_parts(say)):
        purpose = part.purpose or (plan.primary if plan else "")
        emotion, intensity = STRATEGY_EMOTION.get(purpose, ("warm", 0.25))
        segments.append(SpeechSegment(text=part.say, style=style[:24], emotion=emotion, emotion_intensity=intensity,
                                      speed=speed, part=i))
    return SpeechScript(director="rules", segments=segments, **meta(plan, perception, card_id))


def plain_script(say: Replies, *, plan: Optional[StrategyPlan], perception: Optional[Perception],
                 binding: TTSBinding, card_id: str) -> SpeechScript:
    segs = [SpeechSegment(text=p.say, style=binding.base_style[:24], emotion="neutral", emotion_intensity=0.2,
                          speed=1.0, part=i) for i, p in enumerate(as_parts(say))]
    return SpeechScript(director="plain", segments=segs, **meta(plan, perception, card_id))
