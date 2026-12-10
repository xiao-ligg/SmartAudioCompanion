"""配音脚本的确定性校验。LLM 导演和用户手改的脚本都要通过这里。

- 文字不能改：各段文字拼起来（去掉空白）必须和回复完全一致；导演只能切分，不能增删字；
- 克制：情绪强度 ≤ 0.6；safety 策略下强度 ≤ 0.3、不加非语言声音、语速 ≤ 1.0；
- 语速 0.85–1.15（相对实例基础语速）；单段停顿 ≤ 1000ms，总停顿 ≤ 1500ms；
- 非语言声音每条回复最多 1 个，只能是白名单里的；
- 风格描述过一遍 TTS 风格指令过滤（哭腔、尖叫、模仿真人等会被去掉），最多 24 字；
- 强调词必须是该段原文里的词，最多 2 个。
"""

from __future__ import annotations

import re

from ..guard.voice import sanitize_voice_instruction
from ..schemas import SpeechScript
from .rules import MAX_SEGMENTS

MAX_INTENSITY, SAFETY_INTENSITY = 0.6, 0.3
SPEED_RANGE = (0.85, 1.15)
MAX_PAUSE, MAX_TOTAL_PAUSE = 1000, 1500
STYLE_MAX = 24


class ScriptInvalid(ValueError):
    pass


def _norm(text: str) -> str:
    return re.sub(r"\s+", "", text or "")


def validate_script(script: SpeechScript, say: str, *, strategy: str = "", automatic: bool = False) -> SpeechScript:
    s = script.model_copy(deep=True)
    notes = list(s.notes)
    s.segments = [seg for seg in s.segments if seg.text.strip()]
    if not s.segments:
        raise ScriptInvalid("配音脚本没有任何分段")
    if _norm("".join(seg.text for seg in s.segments)) != _norm(say):
        raise ScriptInvalid("配音脚本改动了回复文字")
    # 模型常把每个 text 两端的空格去掉。用原台词的切片恢复空白，避免合成时英文单词粘连。
    positions = [m.start() for m in re.finditer(r"\S", say)]
    start = count = 0
    for seg in s.segments:
        count += len(_norm(seg.text))
        end = positions[count] if count < len(positions) else len(say)
        seg.text = say[start:end]
        start = end
    while len(s.segments) > MAX_SEGMENTS:
        tail = s.segments.pop()
        s.segments[-1].text += tail.text
        s.segments[-1].pause_after_ms = tail.pause_after_ms
        notes.append(f"分段超过 {MAX_SEGMENTS} 段，已合并")

    safety = strategy == "safety"
    cap = SAFETY_INTENSITY if safety else MAX_INTENSITY
    hi_speed = 1.0 if safety else SPEED_RANGE[1]
    used_nonverbal = False
    for i, seg in enumerate(s.segments):
        if seg.emotion_intensity > cap:
            notes.append(f"第 {i + 1} 段情绪强度 {seg.emotion_intensity:.2f} 收敛到 {cap}（不夸张）")
            seg.emotion_intensity = cap
        speed = max(SPEED_RANGE[0], min(hi_speed, seg.speed))
        if abs(speed - seg.speed) > 1e-6:
            notes.append(f"第 {i + 1} 段语速 {seg.speed:.2f} 收敛到 {speed:.2f}")
            seg.speed = speed
        seg.pause_after_ms = max(0, min(MAX_PAUSE, seg.pause_after_ms))
        if seg.nonverbal:
            if safety or used_nonverbal:
                notes.append(f"第 {i + 1} 段的非语言声音已去掉（{'安全策略下不加' if safety else '每条最多 1 个'}）")
                seg.nonverbal = None
            else:
                used_nonverbal = True
        style, vnotes = sanitize_voice_instruction(seg.style, max_len=STYLE_MAX)
        seg.style = style
        notes += [f"第 {i + 1} 段：{n}" for n in vnotes]
        seg.emphasis = [w for w in seg.emphasis if w and len(w) <= 8 and w in seg.text][:2]
    s.segments[-1].pause_after_ms = 0
    if automatic:
        runs = [s.segments[0]]
        for seg in s.segments[1:]:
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
        s.segments = runs
    total = sum(seg.pause_after_ms for seg in s.segments)
    if total > MAX_TOTAL_PAUSE:
        k = MAX_TOTAL_PAUSE / total
        for seg in s.segments:
            seg.pause_after_ms = int(seg.pause_after_ms * k)
        notes.append("停顿总长超过 1.5 秒，已按比例缩短")
    s.notes = list(dict.fromkeys(notes))
    return s
