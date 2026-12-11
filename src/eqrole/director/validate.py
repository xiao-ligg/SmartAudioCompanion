"""配音脚本的确定性校验。LLM 导演和用户手改的脚本都要通过这里。

- 文字不能改：每条消息的各段文字拼起来（去掉空白）必须和这条消息完全一致；导演只能切分，不能增删字；
- 段属于哪条消息（part）按顺序排列，不跨消息；每条消息最后一段不加停顿（消息之间的间隔由播放端处理）；
- 克制：情绪强度 ≤ 0.6；safety 策略下强度 ≤ 0.3、不加非语言声音、语速 ≤ 1.0；
- 语速 0.85–1.15（相对实例基础语速）；单段停顿 ≤ 1000ms，每条消息总停顿 ≤ 1500ms；
- 非语言声音每条消息最多 1 个、整轮最多 2 个，只能是白名单里的；
- 风格描述过一遍 TTS 风格指令过滤（哭腔、尖叫、模仿真人等会被去掉），最多 24 字；
- 强调词必须是该段原文里的词，最多 2 个。
"""

from __future__ import annotations

import re

from ..guard.voice import sanitize_voice_instruction
from ..schemas import SpeechScript, SpeechSegment
from .rules import MAX_SEGMENTS, Replies, as_parts

MAX_INTENSITY, SAFETY_INTENSITY = 0.6, 0.3
SPEED_RANGE = (0.85, 1.15)
MAX_PAUSE, MAX_TOTAL_PAUSE = 1000, 1500
MAX_NONVERBAL = 2
STYLE_MAX = 24


class ScriptInvalid(ValueError):
    pass


def _norm(text: str) -> str:
    return re.sub(r"\s+", "", text or "")


def _restore_spaces(segs: list[SpeechSegment], say: str) -> None:
    """模型常把每个 text 两端的空格去掉。用原台词的切片恢复空白，避免合成时英文单词粘连。"""
    positions = [m.start() for m in re.finditer(r"\S", say)]
    start = count = 0
    for seg in segs:
        count += len(_norm(seg.text))
        end = positions[count] if count < len(positions) else len(say)
        seg.text = say[start:end]
        start = end


def _merge_same_delivery(segs: list[SpeechSegment]) -> list[SpeechSegment]:
    runs = [segs[0]]
    for seg in segs[1:]:
        prev = runs[-1]
        same_delivery = (prev.emotion, prev.style, prev.speed, prev.emotion_intensity) == (
            seg.emotion, seg.style, seg.speed, seg.emotion_intensity)
        if same_delivery and not seg.nonverbal and not seg.emphasis and not prev.needs_timed_pause(manual=False):
            prev.text += seg.text
            prev.pause_after_ms = seg.pause_after_ms
        else:
            if not prev.ends_at_break():
                raise ScriptInvalid("导演在词句中间改变了读法")
            runs.append(seg)
    return runs


def validate_script(script: SpeechScript, say: Replies, *, strategy: str = "", automatic: bool = False) -> SpeechScript:
    """say 是这一轮的消息（字符串表示只有一条，或 ReplyPart / 字符串列表）。"""
    parts = as_parts(say)
    s = script.model_copy(deep=True)
    notes = list(s.notes)
    segs = [seg for seg in s.segments if seg.text.strip()]
    if not segs:
        raise ScriptInvalid("配音脚本没有任何分段")
    if len(parts) == 1:
        for seg in segs:  # 只有一条消息时，part 一律视为 0（兼容旧脚本）
            seg.part = 0
    if any(seg.part >= len(parts) for seg in segs):
        raise ScriptInvalid("配音脚本的分段指向了不存在的消息")
    if [seg.part for seg in segs] != sorted(seg.part for seg in segs):
        raise ScriptInvalid("配音脚本的分段顺序与消息顺序不一致")

    safety = strategy == "safety"
    cap = SAFETY_INTENSITY if safety else MAX_INTENSITY
    hi_speed = 1.0 if safety else SPEED_RANGE[1]
    nonverbal_used = 0
    out: list[SpeechSegment] = []
    for p, part in enumerate(parts):
        mine = [seg for seg in segs if seg.part == p]
        if not mine:
            raise ScriptInvalid(f"第 {p + 1} 条消息没有配音分段")
        if _norm("".join(seg.text for seg in mine)) != _norm(part.say):
            raise ScriptInvalid("配音脚本改动了回复文字")
        _restore_spaces(mine, part.say)
        while len(mine) > MAX_SEGMENTS:
            tail = mine.pop()
            mine[-1].text += tail.text
            mine[-1].pause_after_ms = tail.pause_after_ms
            notes.append(f"第 {p + 1} 条消息分段超过 {MAX_SEGMENTS} 段，已合并")
        part_nonverbal = False
        for seg in mine:
            label = f"第 {p + 1} 条第 {mine.index(seg) + 1} 段" if len(parts) > 1 else f"第 {mine.index(seg) + 1} 段"
            if seg.emotion_intensity > cap:
                notes.append(f"{label}情绪强度 {seg.emotion_intensity:.2f} 收敛到 {cap}（不夸张）")
                seg.emotion_intensity = cap
            speed = max(SPEED_RANGE[0], min(hi_speed, seg.speed))
            if abs(speed - seg.speed) > 1e-6:
                notes.append(f"{label}语速 {seg.speed:.2f} 收敛到 {speed:.2f}")
                seg.speed = speed
            seg.pause_after_ms = max(0, min(MAX_PAUSE, seg.pause_after_ms))
            if seg.nonverbal:
                if safety or part_nonverbal or nonverbal_used >= MAX_NONVERBAL:
                    reason = "安全策略下不加" if safety else "每条消息最多 1 个、整轮最多 2 个"
                    notes.append(f"{label}的非语言声音已去掉（{reason}）")
                    seg.nonverbal = None
                else:
                    part_nonverbal = True
                    nonverbal_used += 1
            style, vnotes = sanitize_voice_instruction(seg.style, max_len=STYLE_MAX)
            seg.style = style
            notes += [f"{label}：{n}" for n in vnotes]
            seg.emphasis = [w for w in seg.emphasis if w and len(w) <= 8 and w in seg.text][:2]
        mine[-1].pause_after_ms = 0
        if automatic:
            mine = _merge_same_delivery(mine)
        total = sum(seg.pause_after_ms for seg in mine)
        if total > MAX_TOTAL_PAUSE:
            k = MAX_TOTAL_PAUSE / total
            for seg in mine:
                seg.pause_after_ms = int(seg.pause_after_ms * k)
            notes.append("停顿总长超过 1.5 秒，已按比例缩短")
        out += mine
    s.segments = out
    s.notes = list(dict.fromkeys(notes))
    if s.cues is not None and [c.source_text for c in s.cues.items] != [seg.text for seg in out]:
        s.cues = None  # 分段变了，引擎输入转换作废，合成时重新生成或用确定性映射
    return s
