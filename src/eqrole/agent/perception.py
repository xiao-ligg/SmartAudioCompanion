"""声音证据融合：把 emotion2vec、ASR 情绪标签、韵律特征合成 VoiceEvidence。

原则：
- 只描述“听到了什么”（观察 + 来源 + 数值），不写“对方心里怎么想”；
- 来源之间不一致、分布不集中、语音过短 → 写入 uncertainties，交给策略层（倾向追问）。
"""

from __future__ import annotations

import math
from typing import Optional

from ..schemas import EmotionScore, Prosody, VoiceEvidence, VoiceHint

# 细粒度情绪 → 粗粒度标签（统一 emotion2vec 9 类与 ASR 7 类）
COARSE: dict[str, Optional[str]] = {
    "happy": "positive",
    "neutral": "calm",
    "sad": "low",
    "fearful": "tense",
    "angry": "irritated",
    "disgusted": "irritated",
    "surprised": "surprise",
    "other": None,
    "unknown": None,
}
COARSE_ZH = {
    "positive": "偏积极",
    "calm": "偏平静",
    "low": "偏低落",
    "tense": "偏紧张",
    "irritated": "偏烦躁或不满",
    "surprise": "偏惊讶",
}
EMOTION_ZH = {
    "angry": "生气", "disgusted": "厌恶", "fearful": "恐惧", "happy": "开心", "neutral": "中性",
    "other": "其他", "sad": "难过", "surprised": "惊讶", "unknown": "未知",
}
MARGIN_THRESHOLD = 0.15
SER_TOP_K = 3

# 文字里“说自己没事”的表达 / 明确的负面表达
_FINE_WORDS = ("没事", "挺好", "还好", "没关系", "无所谓", "不要紧", "还行")
_NEG_WORDS = ("难过", "伤心", "崩溃", "好烦", "焦虑", "失望", "压力好大", "绝望")


def _zh(label: Optional[str]) -> str:
    return EMOTION_ZH.get(label or "", label or "未知")


def _describe_prosody(p: Prosody) -> str:
    parts = [f"时长 {p.duration_s:.1f} 秒"]
    if p.speech_rate_cps is not None:
        level = "偏慢" if p.speech_rate_cps < 3.2 else ("偏快" if p.speech_rate_cps > 5.8 else "适中")
        parts.append(f"语速约 {p.speech_rate_cps:.1f} 字/秒（{level}）")
    if p.pause_ratio is not None:
        level = "较多" if p.pause_ratio > 0.35 else ("较少" if p.pause_ratio < 0.15 else "一般")
        parts.append(f"停顿占比 {p.pause_ratio:.0%}（{level}）")
    if p.energy_db is not None:
        level = "偏轻" if p.energy_db < -35 else ("偏响" if p.energy_db > -20 else "适中")
        parts.append(f"音量 {p.energy_db:.0f} dBFS（{level}，受麦克风增益影响）")
    return "；".join(parts)


def fuse_voice_evidence(*, ser_scores: Optional[list[EmotionScore]] = None, asr_emotion: Optional[str] = None,
                        language: Optional[str] = None, prosody: Optional[Prosody] = None,
                        simulated: bool = False, ser_error: Optional[str] = None) -> VoiceEvidence:
    ev = VoiceEvidence(simulated=simulated, language=language)
    observations: list[str] = []
    uncertainties: list[str] = []

    if ser_scores:
        scores = sorted(ser_scores, key=lambda s: s.prob, reverse=True)
        ev.ser_scores = scores[:SER_TOP_K]
        ev.sources.append("emotion2vec")
        top = scores[0]
        second = scores[1].prob if len(scores) > 1 else 0.0
        ev.ser_margin = round(top.prob - second, 3)
        probs = [s.prob for s in scores if s.prob > 0]
        if len(scores) > 1 and probs:
            total = sum(probs)
            h = -sum((p / total) * math.log(p / total) for p in probs)
            ev.ser_entropy = round(h / math.log(len(scores)), 3)
        dist = "，".join(f"{_zh(s.label)} {s.prob:.0%}" for s in ev.ser_scores)
        observations.append(f"emotion2vec 声学情绪分布：{dist}")
        coarse = COARSE.get(top.label)
        if coarse:
            ev.coarse["emotion2vec"] = coarse
        else:
            uncertainties.append("emotion2vec 无法把这段语音归入明确的情绪类别")
        if len(scores) > 1 and ev.ser_margin < MARGIN_THRESHOLD:
            uncertainties.append(
                f"emotion2vec 前两项接近（{_zh(scores[0].label)} {scores[0].prob:.0%} / "
                f"{_zh(scores[1].label)} {scores[1].prob:.0%}），声学情绪不确定")
    elif ser_error:
        uncertainties.append(f"情绪识别未成功（{ser_error[:60]}），缺少一项声学线索")

    if asr_emotion:
        ev.asr_emotion = asr_emotion
        ev.sources.append("asr_emotion")
        observations.append(f"ASR 附带的情绪标签：{_zh(asr_emotion)}")
        coarse = COARSE.get(asr_emotion)
        if coarse:
            ev.coarse["asr_emotion"] = coarse

    if prosody:
        ev.prosody = prosody
        ev.sources.append("prosody")
        observations.append("韵律：" + _describe_prosody(prosody))
        if prosody.duration_s < 1.0:
            uncertainties.append("语音较短（不足 1 秒），声学线索参考价值有限")

    labels = set(ev.coarse.values())
    if len(ev.coarse) >= 2:
        ev.agreement = "agree" if len(labels) == 1 else "disagree"
        if ev.agreement == "disagree":
            detail = "；".join(f"{src}：{COARSE_ZH.get(lb, lb)}" for src, lb in ev.coarse.items())
            uncertainties.append(f"不同声学来源的判断不一致（{detail}）")
    elif len(ev.coarse) == 1:
        ev.agreement = "single_source"

    ev.available = bool(ev.sources)
    ev.observations = observations
    ev.uncertainties = uncertainties
    return ev


def evidence_from_hint(hint: VoiceHint) -> VoiceEvidence:
    return fuse_voice_evidence(ser_scores=hint.ser_scores or None, asr_emotion=hint.asr_emotion,
                               prosody=hint.prosody, simulated=True)


def text_voice_conflicts(text: str, ev: Optional[VoiceEvidence]) -> list[str]:
    """文字线索与声学线索的明显矛盾（只提示“不一致”，不判定哪个是真的）。"""
    if not ev or not ev.coarse:
        return []
    labels = set(ev.coarse.values())
    out = []
    fine = next((w for w in _FINE_WORDS if w in text), None)
    if fine and labels & {"low", "tense", "irritated"}:
        lb = next(lb for lb in ("low", "tense", "irritated") if lb in labels)
        out.append(f"文字里说“{fine}”，但声学线索{COARSE_ZH[lb]}，两者不一致，不能据此认定对方的真实感受")
    neg = next((w for w in _NEG_WORDS if w in text), None)
    if neg and labels == {"positive"}:
        out.append(f"文字里提到“{neg}”，但声学线索偏积极，可能是自嘲或轻描淡写，需要留意")
    return out
