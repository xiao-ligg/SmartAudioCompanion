from eqrole.agent.perception import evidence_from_hint, fuse_voice_evidence, text_voice_conflicts
from eqrole.schemas import EmotionScore, Prosody, VoiceHint


def S(*pairs):
    return [EmotionScore(label=lb, prob=p) for lb, p in pairs]


def test_agreeing_sources():
    ev = fuse_voice_evidence(ser_scores=S(("sad", 0.7), ("neutral", 0.2)), asr_emotion="sad")
    assert ev.available and ev.agreement == "agree"
    assert ev.coarse == {"emotion2vec": "low", "asr_emotion": "low"}
    assert not ev.uncertainties
    # 只描述声学现象，不写心理状态
    assert all("感到" not in o and "心里" not in o for o in ev.observations)


def test_disagreeing_sources_create_uncertainty():
    ev = fuse_voice_evidence(ser_scores=S(("sad", 0.55), ("neutral", 0.3)), asr_emotion="neutral")
    assert ev.agreement == "disagree"
    assert any("不一致" in u for u in ev.uncertainties)


def test_small_margin_creates_uncertainty():
    ev = fuse_voice_evidence(ser_scores=S(("neutral", 0.41), ("sad", 0.38), ("angry", 0.1)))
    assert ev.ser_margin < 0.15
    assert any("前两项接近" in u for u in ev.uncertainties)
    assert ev.agreement == "single_source"
    assert 0 < ev.ser_entropy <= 1


def test_short_audio_and_prosody_description():
    ev = fuse_voice_evidence(prosody=Prosody(duration_s=0.6, speech_rate_cps=2.5, energy_db=-40, pause_ratio=0.5))
    assert any("较短" in u for u in ev.uncertainties)
    obs = ev.observations[0]
    assert "偏慢" in obs and "偏轻" in obs and "较多" in obs


def test_unknown_label_is_uncertain():
    ev = fuse_voice_evidence(ser_scores=S(("unknown", 0.6), ("neutral", 0.2)))
    assert "emotion2vec" not in ev.coarse
    assert any("无法" in u for u in ev.uncertainties)


def test_ser_error_recorded():
    ev = fuse_voice_evidence(asr_emotion="happy", ser_error="CUDA OOM")
    assert any("情绪识别未成功" in u for u in ev.uncertainties)


def test_text_voice_conflict():
    ev = fuse_voice_evidence(ser_scores=S(("sad", 0.6), ("neutral", 0.3)))
    conflicts = text_voice_conflicts("没事啊，我挺好的", ev)
    assert conflicts and "不能据此认定" in conflicts[0]
    assert text_voice_conflicts("今天考得不错", ev) == []
    assert text_voice_conflicts("没事", None) == []


def test_hint_marked_simulated():
    ev = evidence_from_hint(VoiceHint(ser_scores=S(("happy", 0.5), ("neutral", 0.3)), asr_emotion="happy"))
    assert ev.simulated and ev.agreement == "agree"
