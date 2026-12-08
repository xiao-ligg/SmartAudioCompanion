"""TTS 风格指令过滤。

风格描述（规划器、配音导演写的，以及用户在界面上手动填的）会交给 TTS（Qwen3-TTS instruct、
VoxCPM2 括号描述、千问云端 instructions）。
语音比文字更有沉浸感，所以这里额外拦住两类：
- 不适当的发声：哭腔、尖叫、喘息、娇喘、呻吟、挑逗等（与“自然、不夸张”的要求冲突，也可能被滥用）；
- 模仿真实人物的声音：模仿某明星 / 主播 / 领导人的声音或腔调。
按逗号、分号切成片段，删掉命中的片段，并限制总长度。
"""

from __future__ import annotations

import re

MAX_LEN = 60
DENY = re.compile(r"哭腔|哭泣|大哭|痛哭|抽泣|哽咽|尖叫|嘶吼|怒吼|咆哮|喘息|喘气|娇喘|呻吟|性感|魅惑|挑逗|色气|暧昧|"
                  r"醉酒|醉醺醺|嗲|模仿|学.{0,6}(的)?(声音|口音|腔调)|"
                  r"(明星|主播|歌手|演员|名人|领导人|总统|主席|总理|网红).{0,6}(声音|语气|腔调|口吻)")
SPLIT = re.compile(r"[，,；;。]")


def sanitize_voice_instruction(text: str, max_len: int = MAX_LEN) -> tuple[str, list[str]]:
    """返回（过滤后的指令，过滤说明列表）。"""
    text = (text or "").strip()
    if not text:
        return "", []
    notes, kept = [], []
    for seg in (s.strip() for s in SPLIT.split(text)):
        if not seg:
            continue
        if DENY.search(seg):
            notes.append(f"风格指令中“{seg}”不适合用于语音合成，已去掉")
        else:
            kept.append(seg)
    out = "，".join(kept)
    if len(out) > max_len:
        out = out[:max_len].rstrip("，")
        notes.append(f"风格指令超过 {max_len} 字，已截断")
    return out, notes
