"""各引擎输入转换的词表与校验。词表来自各引擎的官方文档（见 docs/tts.md），只保留适合陪伴对话的部分。

所有带标签的正文都必须满足：去掉方括号标签后与导演段原文一致（不增删字）。
"""

from __future__ import annotations

import re
from typing import Optional

from ...guard.voice import sanitize_voice_instruction
from ...schemas import SegmentCue, SpeechSegment

TAG = re.compile(r"\[([^\[\]\n]{1,40})\]")
SOMBER = {"sad", "concerned", "apologetic", "serious"}

# ---- Fish Audio S2 Pro：自由文本标签；这里限定一组经过官方列举、语气克制的
FISH_EMOTIONS = {"happy", "sad", "excited", "calm", "nervous", "confident", "surprised", "delighted", "worried",
                 "empathetic", "embarrassed", "moved", "relaxed", "grateful", "curious", "hopeful", "determined",
                 "sympathetic", "compassionate",
                 # 官方列表之外、但 S2 能理解的常见描述（自由文本标签），陪伴对话里常用
                 "serious", "warm", "gentle", "amused", "playful", "encouraging", "reassuring", "cheerful"}
FISH_TONES = {"soft tone", "whispering", "low voice", "emphasis", "short pause", "pause"}
FISH_SOUNDS = {"chuckling", "laughing", "sigh", "inhale", "exhale", "clear throat"}
FISH_MODIFIERS = ("slightly ", "very ")

# ---- Qwen-Audio-TTS 3.x：固定词表。控制标签一直生效到下一个控制标签；副语言标签在插入处发声
QA_CONTROL = {"empathetic": "共情", "curious": "好奇", "excited": "兴奋", "serious": "认真", "tired": "疲惫",
              "whispers": "耳语", "sad": "低落", "mischievously": "调皮", "reluctantly": "不情愿", "amazed": "惊讶"}
QA_SOUNDS = {"giggles": "轻笑", "laughing": "笑出声", "sighing": "叹气", "gasp": "倒吸气",
             "clears throat": "清嗓", "cough": "咳嗽", "snorts": "哼声"}

LAUGHS = {"chuckling", "laughing", "giggles", "snorts"}
MAX_SOUNDS_PER_PART, MAX_SOUNDS = 1, 2

# ---- IndexTTS 情感向量的维度顺序（官方要求的顺序，不能变）
EMO_KEYS = ("happy", "angry", "sad", "afraid", "disgusted", "melancholic", "surprised", "calm")
EMO_CAPS = {"angry": 0.15, "afraid": 0.15, "disgusted": 0.1}  # 陪伴对话里不需要强烈的负面情绪

INSTRUCTION_MAX = 40
LANGUAGE_WORDS = re.compile(r"(中文|汉语|普通话|英文|英语|日语|韩语|粤语|方言|用.{0,4}话[说讲]|in (English|Chinese)|"
                            r"speak (English|Chinese|Cantonese))", re.I)


def strip_tags(text: str) -> str:
    return TAG.sub("", text or "")


def _norm(text: str) -> str:
    return re.sub(r"\s+", "", text or "")


def _fish_kind(tag: str) -> Optional[str]:
    base = tag
    for m in FISH_MODIFIERS:
        if base.startswith(m):
            base = base[len(m):]
    if base in FISH_EMOTIONS:
        return "emotion"
    if tag in FISH_TONES:
        return "tone"
    if tag in FISH_SOUNDS:
        return "sound"
    return None


def _qa_kind(tag: str) -> Optional[str]:
    return "emotion" if tag in QA_CONTROL else "sound" if tag in QA_SOUNDS else None


KINDS = {"fish_tags": _fish_kind, "qwen_audio": _qa_kind}


class TagBudget:
    """整轮的非语言声音额度：每条消息最多 1 个、整轮最多 2 个。"""

    def __init__(self):
        self.parts: set[int] = set()
        self.total = 0

    def take(self, part: int) -> bool:
        if part in self.parts or self.total >= MAX_SOUNDS:
            return False
        self.parts.add(part)
        self.total += 1
        return True


def clean_tagged(profile: str, seg: SpeechSegment, tagged: Optional[str], *, strategy: str,
                 budget: TagBudget) -> tuple[Optional[str], list[str]]:
    """校验并修正带标签的正文。原文被改动时整段作废（返回 None）；
    词表外的标签、超出额度的声音、不合时宜的笑声直接去掉。"""
    if not tagged:
        return None, []
    kind_of = KINDS[profile]
    if _norm(strip_tags(tagged)) != _norm(seg.text):
        return None, ["标签版正文改动了台词，已弃用"]
    notes: list[str] = []
    out: list[str] = []
    pos = 0
    emotions = 0
    somber = seg.emotion in SOMBER
    emphasis_left = max(1, len(re.findall(r"[。！？!?…]+", seg.text)))  # 每句最多强调一处
    for m in TAG.finditer(tagged):
        out.append(tagged[pos:m.start()])
        pos = m.end()
        tag = m.group(1).strip().lower()
        kind = kind_of(tag)
        if kind is None:  # 词表外的标签只去掉这一个，其余照用
            notes.append(f"去掉了词表外的标签 [{tag}]")
            continue
        if kind == "sound":
            if strategy == "safety" or (tag in LAUGHS and somber):
                notes.append(f"去掉了不合时宜的 [{tag}]")
                continue
            if not budget.take(seg.part):
                notes.append(f"非语言声音超出额度，去掉了 [{tag}]")
                continue
        if tag == "emphasis":
            if emphasis_left <= 0:
                notes.append("强调过多，去掉了多余的 [emphasis]")
                continue
            emphasis_left -= 1
        if kind == "emotion":
            emotions += 1
            if profile == "qwen_audio":
                somber = seg.emotion in SOMBER or tag in {"serious", "sad", "empathetic"}
            if strategy == "safety" and tag not in ("calm", "empathetic", "soft tone", "slightly calm"):
                notes.append(f"安全话题下去掉了情绪标签 [{tag}]")
                continue
        out.append(f"[{tag}]")
    out.append(tagged[pos:])
    text = "".join(out)
    sentences = max(1, len(re.findall(r"[。！？!?…]+", seg.text)))
    max_controls = 2 * sentences if profile == "qwen_audio" else sentences + 1
    if emotions > max_controls or len(TAG.findall(text)) > 3 * sentences:
        return None, ["标签过多，已弃用"]
    return text, notes


def clean_instruction(text: Optional[str], seg: SpeechSegment) -> tuple[Optional[str], list[str]]:
    if not text or not text.strip():
        return None, []
    cleaned, notes = sanitize_voice_instruction(text.strip(), max_len=INSTRUCTION_MAX)
    if not cleaned:
        return None, notes or ["风格指令为空"]
    if LANGUAGE_WORDS.search(cleaned):  # 引擎要求指令里指定的语种与正文一致；语种由正文和音色决定，指令只管语气
        return None, ["风格指令里指定了语种或方言，已弃用"]
    return cleaned, notes


def clean_weights(weights: Optional[dict[str, float]], seg: SpeechSegment,
                  strategy: str) -> tuple[Optional[dict[str, float]], list[str]]:
    if not weights:
        return None, []
    out = {}
    for k in EMO_KEYS:
        try:
            v = float(weights.get(k) or 0.0)
        except (TypeError, ValueError):
            v = 0.0
        out[k] = round(max(0.0, min(EMO_CAPS.get(k, 1.0), v)), 3)
    if strategy == "safety":
        out["happy"], out["surprised"] = 0.0, 0.0
    if sum(out.values()) <= 0.05:
        return None, ["情感权重全为 0，已弃用"]
    return out, []


def make_cue(profile: str, seg: SpeechSegment, item: dict, *, strategy: str,
             budget: TagBudget) -> tuple[Optional[SegmentCue], list[str]]:
    notes: list[str] = []
    cue = SegmentCue(source_text=seg.text)
    if profile in ("fish_tags", "qwen_audio"):
        cue.tagged_text, n = clean_tagged(profile, seg, item.get("tagged_text"), strategy=strategy, budget=budget)
        notes += n
    if profile in ("qwen_audio", "instruct"):
        cue.instruction, n = clean_instruction(item.get("instruction"), seg)
        notes += n
    if profile == "emo_vector":
        cue.emo_weights, n = clean_weights(item.get("emotions"), seg, strategy)
        notes += n
    if not (cue.tagged_text or cue.instruction or cue.emo_weights):
        return None, notes
    return cue, notes


def normalize_emo(vec: list[float]) -> list[float]:
    """IndexTTS webui 的 normalize_emo_vec：按维度加权（压低容易读怪的情绪），总和不超过 0.8。"""
    bias = (0.9375, 0.875, 1.0, 1.0, 0.9375, 0.9375, 0.6875, 0.5625)
    out = [max(0.0, v) * b for v, b in zip(vec, bias)]
    total = sum(out)
    if total > 0.8:
        out = [v * 0.8 / total for v in out]
    return [round(v, 4) for v in out]
