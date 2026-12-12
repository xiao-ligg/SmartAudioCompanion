"""LLM 配音导演：千问结构化输出（DIRECTOR_MODEL，默认 qwen3.8-flash）。

代码先把每条消息切成句子并编号，模型只给句子分组、为每组标注读法，不重抄台词。所以：
- 段的边界只会落在句子之间，一句之内情绪不变；
- 模型不会改动台词；
- 每条消息至少单独成段，不同消息可以按各自的目的换语气；同一条消息里只有明显转折才分组。
"""

from __future__ import annotations

import secrets
from typing import Optional

from pydantic import BaseModel, Field

from ..cards import Catalog
from ..llm.client import LLMClient, chat_model
from ..llm.prompts import render
from ..schemas import (NonVerbal, Perception, ReplyPart, RoleCard, SpeechEmotion, SpeechScript, SpeechSegment,
                       StrategyPlan, TTSBinding)
from .rules import MAX_AUTO_GROUPS, meta, sentences

PURPOSE_ZH = {"listen": "倾听回应", "comfort": "安慰", "clarify": "追问澄清", "advise": "建议",
              "disagree": "提出不同看法", "safety": "安全支持"}


class DirectorGroup(BaseModel):
    sentences: list[int] = Field(min_length=1)
    style: str = ""
    emotion: SpeechEmotion = "neutral"
    emotion_intensity: float = 0.3
    speed: float = 1.0
    pause_after_ms: int = 0
    nonverbal: Optional[NonVerbal] = None
    emphasis: list[str] = []


class DirectorOut(BaseModel):
    groups: list[DirectorGroup] = Field(min_length=1)


def describe_prev(prev: Optional[SpeechScript]) -> str:
    if not prev or not prev.segments:
        return ""
    seg = prev.segments[-1]
    return f"{seg.style or '平和'}（{seg.emotion}，强度 {seg.emotion_intensity:.1f}，语速 {seg.speed:.2f}）"


def number_sentences(parts: list[ReplyPart]) -> list[tuple[int, str]]:
    """[(消息序号, 句子)]，全局编号即列表下标。"""
    return [(p, s) for p, part in enumerate(parts) for s in (sentences(part.say) or [part.say])]


def assemble(groups: list[DirectorGroup], numbered: list[tuple[int, str]]) -> tuple[list[SpeechSegment], list[str]]:
    """把模型的分组拼回导演段。宽松修正：漏掉的句子并入前一组，跨消息的组在消息边界拆开，
    每条消息超过 MAX_AUTO_GROUPS 组时多出的并入最后一组。"""
    notes: list[str] = []
    owner: dict[int, int] = {}  # 句子 → 组
    for g_idx, g in enumerate(sorted(groups, key=lambda g: min(g.sentences))):
        for i in g.sentences:
            if 0 <= i < len(numbered) and i not in owner:
                owner[i] = g_idx
    ordered = sorted(groups, key=lambda g: min(g.sentences))
    if len(owner) < len(numbered):
        notes.append("导演漏标了部分句子，已沿用前一句的读法")
    segs: list[SpeechSegment] = []
    current: Optional[tuple[int, int]] = None  # (组, 消息)
    emitted: set[int] = set()  # 已经出过段的组：非语言声音只放在一组的第一段
    for i, (part, text) in enumerate(numbered):
        g_idx = owner.get(i, current[0] if current else min(owner.values(), default=0))
        key = (g_idx, part)
        if segs and key == current:
            segs[-1].text += text
            continue
        g = ordered[min(g_idx, len(ordered) - 1)]
        delivery = g.model_dump(exclude={"sentences"})
        if g_idx in emitted:
            delivery["nonverbal"] = None
            if current and current[0] == g_idx and current[1] != part:
                notes.append("导演的一组跨了两条消息，已在消息边界拆开")
        emitted.add(g_idx)
        segs.append(SpeechSegment(text=text, part=part, **delivery))
        current = key
    out: list[SpeechSegment] = []
    for seg in segs:
        same_part = [s for s in out if s.part == seg.part]
        if len(same_part) >= MAX_AUTO_GROUPS:
            same_part[-1].text += seg.text
            same_part[-1].pause_after_ms = seg.pause_after_ms
            notes.append(f"第 {seg.part + 1} 条消息分组超过 {MAX_AUTO_GROUPS} 组，已合并")
            continue
        out.append(seg)
    return out, list(dict.fromkeys(notes))


def llm_script(llm: LLMClient, *, parts: list[ReplyPart], plan: Optional[StrategyPlan],
               perception: Optional[Perception], card: RoleCard, binding: TTSBinding, catalog: Catalog,
               prev: Optional[SpeechScript] = None, model: Optional[str] = None) -> SpeechScript:
    boundary = f"data-{secrets.token_hex(4)}"
    strategy = catalog.strategies.get(plan.primary) if plan else None
    numbered = number_sentences(parts)
    system = render("voice_director.md", role_name=card.name, voice_description=card.voice_description or "（未描述）",
                    base_style=binding.base_style or "自然", qwen_inline=binding.engine == "qwen_cloud_plus")
    listing = []
    for p, part in enumerate(parts):
        purpose = PURPOSE_ZH.get(part.purpose or "", "")
        listing.append(f"第 {p + 1} 条消息" + (f"（目的：{purpose}）" if purpose else ""))
        listing += [f"  [{i}] {text.strip().replace(boundary, '')}" for i, (q, text) in enumerate(numbered) if q == p]
    user = render("voice_director_user.md", boundary=boundary, listing="\n".join(listing), n_parts=len(parts),
                  strategy=strategy, plan=plan,
                  affect=(perception.affect_hypothesis if perception and perception.affect_hypothesis else ""),
                  prev_style=describe_prev(prev))
    out = chat_model(llm, [{"role": "system", "content": system}, {"role": "user", "content": user}], DirectorOut,
                     model=model, temperature=0.3, strict_output=True)
    segments, notes = assemble(out.groups, numbered)
    return SpeechScript(director="llm", segments=segments, notes=notes, **meta(plan, perception, card.id))
