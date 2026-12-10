"""LLM 配音导演：千问结构化输出（DIRECTOR_MODEL，默认 qwen3.8-flash）。"""

from __future__ import annotations

import secrets
from typing import Optional

from pydantic import BaseModel

from ..cards import Catalog
from ..llm.client import LLMClient, chat_model
from ..llm.prompts import render
from ..schemas import Perception, RoleCard, SpeechScript, SpeechSegment, StrategyPlan, TTSBinding
from .rules import meta


class DirectorOut(BaseModel):
    segments: list[SpeechSegment]


def describe_prev(prev: Optional[SpeechScript]) -> str:
    if not prev or not prev.segments:
        return ""
    seg = prev.segments[-1]
    return f"{seg.style or '平和'}（{seg.emotion}，强度 {seg.emotion_intensity:.1f}，语速 {seg.speed:.2f}）"


def llm_script(llm: LLMClient, *, say: str, plan: Optional[StrategyPlan], perception: Optional[Perception],
               card: RoleCard, binding: TTSBinding, catalog: Catalog, prev: Optional[SpeechScript] = None,
               model: Optional[str] = None) -> SpeechScript:
    boundary = f"data-{secrets.token_hex(4)}"
    strategy = catalog.strategies.get(plan.primary) if plan else None
    system = render("voice_director.md", role_name=card.name, voice_description=card.voice_description or "（未描述）",
                    base_style=binding.base_style or "自然")
    user = render("voice_director_user.md", boundary=boundary, say=say.replace(boundary, ""),
                  strategy=strategy, plan=plan,
                  affect=(perception.affect_hypothesis if perception and perception.affect_hypothesis else ""),
                  prev_style=describe_prev(prev))
    out = chat_model(llm, [{"role": "system", "content": system}, {"role": "user", "content": user}], DirectorOut,
                     model=model, temperature=0.3)
    return SpeechScript(director="llm", segments=out.segments, **meta(plan, perception, card.id))
