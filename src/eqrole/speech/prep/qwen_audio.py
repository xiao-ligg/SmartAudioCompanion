"""把 Plus 的句中标签与整组读法对齐。非语言声音的额度以整轮为单位。"""

from __future__ import annotations

import re

from ...schemas import EngineCues, SegmentCue, SpeechScript, SpeechSegment
from ...director.validate import ScriptInvalid
from ..engines.base import cue_of
from .profiles import QA_CONTROL, QA_SOUNDS, TAG, TagBudget, clean_tagged

QA_NONVERBAL = {"light_laugh": "[giggles]", "sigh": "[sighing]", "breath": "[gasp]"}
EMOTION_TAGS = {"concerned": "empathetic", "apologetic": "empathetic", "serious": "serious",
                "sad": "sad", "playful": "mischievously", "happy": "excited"}


def _has_sound(text: str) -> bool:
    return any(tag in QA_SOUNDS for tag in TAG.findall(text))


def _restore_text(text: str, tagged: str) -> str:
    """模型会丢掉句间空格。只取标签位置，读出的文字逐字来自原台词。"""
    positions = [m.start() for m in re.finditer(r"\S", text)] + [len(text)]
    pieces = []
    last = count = start = 0
    for tag in TAG.finditer(tagged):
        count += len(re.sub(r"\s+", "", tagged[last:tag.start()]))
        end = positions[count]
        pieces.extend((text[start:end], tag.group()))
        last, start = tag.end(), end
    return "".join(pieces) + text[start:]


def prepare_qwen(script: SpeechScript, engine: str, strategy: str) -> SpeechScript:
    """手动标注优先。先保留句中发声位置，再用导演的段首提示补空缺。"""
    out = script.model_copy(deep=True)
    cues = out.cues
    if not cues or cues.engine != engine or len(cues.items) != len(out.segments):
        cues = EngineCues(engine=engine, profile="qwen_audio",
                          items=[SegmentCue(source_text=seg.text) for seg in out.segments])
    out.cues = cues
    budget = TagBudget()
    for i, seg in enumerate(out.segments):
        cue = cues.items[i]
        if cue.source_text != seg.text:
            cue = cues.items[i] = SegmentCue(source_text=seg.text)
        manual = seg.inline_text is not None
        raw = seg.inline_text if manual else cue.tagged_text
        if manual:
            cue.instruction = None  # 风格、语速和情绪沿用本次手动调整
            seg.nonverbal = None
        if raw is None:
            continue
        if raw == seg.text:
            cue.tagged_text = seg.text
            continue
        cleaned, notes = clean_tagged("qwen_audio", seg, raw, strategy=strategy, budget=budget)
        if manual and (not cleaned or notes):
            reason = "，".join(notes) or "行内读法不能为空"
            raise ScriptInvalid(f"第 {i + 1} 段的行内读法无效，请只在原台词中插入合适的标签。{reason}")
        cues.notes.extend(f"第 {i + 1} 段：{note}" for note in notes)
        cue.tagged_text = _restore_text(seg.text, cleaned) if cleaned else None

    for seg, cue in zip(out.segments, cues.items):
        if seg.nonverbal not in QA_NONVERBAL:
            continue
        sound = QA_NONVERBAL[seg.nonverbal]
        seg.nonverbal = None
        if seg.part in budget.parts:
            continue
        tagged = sound + (cue.tagged_text or seg.text)
        cleaned, notes = clean_tagged("qwen_audio", seg, tagged, strategy=strategy, budget=budget)
        cues.notes.extend(notes)
        if cleaned:
            cue.tagged_text = cleaned
    return out


def delivery_text(seg: SpeechSegment) -> str:
    cue = cue_of(seg)
    text = cue.tagged_text if cue and cue.tagged_text else seg.text
    if TAG.search(seg.text):
        # 台词里提到的标签只是文字，不能自行触发发声或改变情绪。
        text = seg.text.replace("[", "［").replace("]", "］")
    if seg.nonverbal in QA_NONVERBAL and not _has_sound(text):
        return QA_NONVERBAL[seg.nonverbal] + text
    return text


def leading_control(seg: SpeechSegment) -> str:
    """只有开头的控制标签能切换上一段延续过来的语气。"""
    text = delivery_text(seg).lstrip()
    while match := TAG.match(text):
        if match[1] in QA_CONTROL:
            return match[1]
        text = text[match.end():].lstrip()
    return ""


def transition_tag(seg: SpeechSegment) -> str:
    if leading_control(seg) or seg.inline_text is not None:
        return ""
    tag = EMOTION_TAGS.get(seg.emotion)
    return f"[{tag}]" if tag else ""
