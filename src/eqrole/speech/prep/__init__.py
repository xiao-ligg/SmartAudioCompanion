"""配音输入转换：按实例绑定的 TTS 引擎，把台词转成该引擎最擅长的输入。

导演脚本（SpeechScript）与引擎无关；这里用 DIRECTOR_MODEL（默认 qwen3.8-flash）按引擎特性补一层：
- fish_tags：Fish S2 Pro 的行内英文标签（情绪、语气、停顿、非语言声音）；
- qwen_audio：Qwen-Audio-TTS 的整段 instruction + 固定词表的行内标签；
- emo_vector：IndexTTS 的 8 维情感权重（可以混合，比查表细）；
- instruct：Qwen3-TTS CustomVoice / VoxCPM2 的自然语言风格描述。

转换按句进行，和配音导演用同一套句子编号，所以两者可以并行（省掉一次串行的 LLM 调用）：
导演决定哪几句一组、怎么分段，转换决定每句交给引擎的具体输入；拼回时把一段里各句的结果合起来。
每轮只调用一次 LLM，结果逐句校验，存进 script.cues；不合格的部分在合成时退回确定性映射。
只有实例的导演模式是 llm 时才调用；失败不影响合成。
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Callable, Optional

from pydantic import BaseModel, Field

from ...director.llm import PURPOSE_ZH, number_sentences
from ...director.rules import STRATEGY_EMOTION
from ...llm.client import LLMClient, chat_model
from ...llm.prompts import render
from ...schemas import (EngineCues, Perception, ReplyPart, RoleCard, SegmentCue, SpeechScript, SpeechSegment,
                        StrategyPlan, TTSBinding)
from .profiles import EMO_KEYS, QA_CONTROL, QA_SOUNDS, TagBudget, make_cue

log = logging.getLogger(__name__)


class EmoWeights(BaseModel):
    happy: float = 0.0
    angry: float = 0.0
    sad: float = 0.0
    afraid: float = 0.0
    disgusted: float = 0.0
    melancholic: float = 0.0
    surprised: float = 0.0
    calm: float = 0.0


class PrepItem(BaseModel):
    i: int
    tagged_text: Optional[str] = None
    instruction: Optional[str] = None
    emotions: Optional[EmoWeights] = None


class PrepOut(BaseModel):
    items: list[PrepItem] = Field(default_factory=list)


@dataclass
class SentencePrep:
    """按句的转换结果（与导演的句子编号一致）。"""
    engine: str
    profile: str
    model: str
    sentences: list[tuple[int, str]]  # (消息序号, 句子)
    cues: list[Optional[SegmentCue]]
    notes: list[str] = field(default_factory=list)


def _norm(text: str) -> str:
    return re.sub(r"\s+", "", text or "")


def _hints(parts: list[ReplyPart], sentences: list[tuple[int, str]], plan: Optional[StrategyPlan],
           script: Optional[SpeechScript]) -> list[dict]:
    """每句的读法提示：有导演脚本时用所在导演段的标注，否则按这条消息的目的查表。"""
    owner: list[Optional[SpeechSegment]] = [None] * len(sentences)
    if script is not None:
        i = 0
        for seg in script.segments:
            acc = ""
            while i < len(sentences) and len(_norm(acc)) < len(_norm(seg.text)):
                acc += sentences[i][1]
                owner[i] = seg
                i += 1
    out = []
    for (p, _), seg in zip(sentences, owner):
        if seg is not None:
            out.append({"emotion": seg.emotion, "intensity": round(seg.emotion_intensity, 2), "style": seg.style,
                        "nonverbal_hint": seg.nonverbal, "emphasis": seg.emphasis})
        else:
            purpose = parts[p].purpose or (plan.primary if plan else "")
            emotion, intensity = STRATEGY_EMOTION.get(purpose, ("warm", 0.25))
            out.append({"emotion": emotion, "intensity": intensity})
    return out


class EnginePrep:
    def __init__(self, llm_getter: Callable[[], LLMClient], model: str):
        self._llm_getter, self.model = llm_getter, model

    def run(self, parts: list[ReplyPart], binding: TTSBinding, profile: Optional[str], *,
            plan: Optional[StrategyPlan], perception: Optional[Perception], card: RoleCard,
            script: Optional[SpeechScript] = None) -> Optional[SentencePrep]:
        """逐句生成引擎输入。script 是已有的导演脚本（用户改过读法时传入，作为提示）；None 时可与导演并行。"""
        if not profile or binding.director != "llm" or not parts:
            return None
        sentences = number_sentences(parts)
        strategy = plan.primary if plan else ""
        hints = _hints(parts, sentences, plan, script)
        rows = [{"i": i, "message": p + 1, "purpose": PURPOSE_ZH.get(parts[p].purpose or "", ""),
                 "text": text.strip(), **hint} for i, ((p, text), hint) in enumerate(zip(sentences, hints))]
        data = {"role": card.name, "voice": card.voice_description or "", "base_style": binding.base_style,
                "strategy": strategy, "user_state": perception.affect_hypothesis if perception else "",
                "sentences": rows}
        if profile == "qwen_audio":
            data["voice_instruction"] = plan.voice_style.instruction if plan else ""
        system = render("tts_prep.md", profile=profile, safety=strategy == "safety", emo_keys=EMO_KEYS,
                        qwen_controls="、".join(f"[{k}] {v}" for k, v in QA_CONTROL.items()),
                        qwen_sounds="、".join(f"[{k}] {v}" for k, v in QA_SOUNDS.items()))
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": json.dumps(data, ensure_ascii=False)}]
        result = SentencePrep(engine=binding.engine, profile=profile, model=self.model, sentences=sentences,
                              cues=[None] * len(sentences))
        try:
            out = chat_model(self._llm_getter(), messages, PrepOut, model=self.model, temperature=0.3,
                             strict_output=True)
        except Exception as e:  # noqa: BLE001 - 转换失败不影响合成
            log.warning("配音输入转换失败（%s）：%s", profile, e)
            result.notes.append(f"配音输入转换（{profile}）未完成，合成时用确定性映射")
            return result
        by_index = {item.i: item for item in out.items}
        budget = TagBudget()
        for i, ((p, text), hint) in enumerate(zip(sentences, hints)):
            item = by_index.get(i)
            if item is None:
                continue
            raw = item.model_dump()
            if raw.get("emotions"):
                raw["emotions"] = dict(raw["emotions"])
            seg = SpeechSegment(text=text, part=p, emotion=hint["emotion"])
            cue, notes = make_cue(profile, seg, raw, strategy=strategy, budget=budget)
            result.cues[i] = cue
            result.notes += [f"第 {i + 1} 句：{n}" for n in notes]
        return result

    @staticmethod
    def attach(script: SpeechScript, prep: Optional[SentencePrep]) -> SpeechScript:
        """把按句的结果拼到导演段上：标签版正文按句拼接，指令取段内第一句的，情感权重取各句平均。
        导演段没有落在句子边界上（用户手改过分段）时不拼。"""
        if prep is None:
            return script
        out = script.model_copy(deep=True)
        cues = EngineCues(engine=prep.engine, profile=prep.profile, model=prep.model, notes=list(prep.notes))
        i = 0
        for seg in out.segments:
            members, acc = [], ""
            while i < len(prep.sentences) and len(_norm(acc)) < len(_norm(seg.text)):
                acc += prep.sentences[i][1]
                members.append(i)
                i += 1
            if _norm(acc) != _norm(seg.text):
                cues.notes.append("导演分段与句子边界不一致，未使用配音输入转换")
                out.cues = None
                out.notes.append("配音输入转换与分段对不上，合成时用确定性映射")
                return out
            got = [prep.cues[k] for k in members]
            if not any(got):
                cues.items.append(SegmentCue(source_text=seg.text))
                continue
            tagged = None
            if any(c and c.tagged_text for c in got):
                tagged = "".join(c.tagged_text if c and c.tagged_text else prep.sentences[k][1]
                                 for k, c in zip(members, got))
            instruction = next((c.instruction for c in got if c and c.instruction), None)
            weights = [c.emo_weights for c in got if c and c.emo_weights]
            mean = {k: round(sum(w[k] for w in weights) / len(weights), 3) for k in EMO_KEYS} if weights else None
            cues.items.append(SegmentCue(source_text=seg.text, tagged_text=tagged, instruction=instruction,
                                         emo_weights=mean))
        out.cues = cues
        return out

    def prepare(self, script: SpeechScript, binding: TTSBinding, profile: Optional[str], *,
                parts: list[ReplyPart], plan: Optional[StrategyPlan], perception: Optional[Perception],
                card: RoleCard) -> SpeechScript:
        """对已有脚本做转换（用户改过读法时）：以脚本的标注为提示，结果拼回脚本。"""
        prep = self.run(parts, binding, profile, plan=plan, perception=perception, card=card, script=script)
        return self.attach(script, prep)
