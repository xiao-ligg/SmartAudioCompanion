from eqrole.agent.planner import apply_rules
from eqrole.agent.safety import detect_risk
from eqrole.schemas import IntentHypothesis, Perception, StrategyPlan, VoiceStyle


def P(label="vent", conf=0.8, clarify=False, risk=()):
    return Perception(intents=[IntentHypothesis(label=label, confidence=conf)], needs_clarification=clarify,
                      risk_flags=list(risk))


def plan(primary="comfort", **kw):
    return StrategyPlan(primary=primary, voice_style=VoiceStyle(instruction="温和"), **kw)


def test_safety_overrides_everything(catalog):
    out = apply_rules(plan("advise"), P(), catalog=catalog, user_text="我真的不想活了", recent_strategies=[],
                      pinned="advise")
    assert out.primary == "safety"
    assert out.key_points[0].startswith("认真对待")
    assert any("安全优先" in n for n in out.rule_notes)


def test_llm_risk_flag_triggers_safety(catalog):
    out = apply_rules(plan("listen"), P(risk=["提到伤害自己"]), catalog=catalog, user_text="……",
                      recent_strategies=[])
    assert out.primary == "safety"


def test_colloquial_phrases_not_flagged():
    assert detect_risk("今天累得想死，笑死我了") == []
    assert detect_risk("有时候觉得活着没意思") != []
    for text in ("考砸了，感觉活着也没什么意思", "活着真没意义", "觉得活着都没啥盼头"):
        assert detect_risk(text) != [], text
    assert detect_risk("这游戏没什么意思") == [] and detect_risk("最近活着好累") == []


def test_low_confidence_forces_clarify(catalog):
    out = apply_rules(plan("advise"), P("unclear", 0.4, clarify=True), catalog=catalog,
                      user_text="唉，最近好烦。", recent_strategies=[])
    assert out.primary == "clarify" and out.secondary == "advise"


def test_explicit_advice_request_not_forced_to_clarify(catalog):
    out = apply_rules(plan("advise"), P("unclear", 0.4, clarify=True), catalog=catalog,
                      user_text="那你觉得我接下来该怎么办？", recent_strategies=[])
    assert out.primary == "advise"


def test_no_third_clarify_in_a_row(catalog):
    out = apply_rules(plan("clarify", secondary="listen", question_to_ask="发生什么了？"), P("unclear", 0.4, True),
                      catalog=catalog, user_text="就是很烦", recent_strategies=["comfort", "clarify", "clarify"])
    assert out.primary == "listen" and out.question_to_ask is None
    assert any("连续两轮追问" in n for n in out.rule_notes)


def test_disagree_requires_acknowledgement(catalog):
    out = apply_rules(plan("disagree", key_points=["通宵效率低"]), P("state_plan", 0.9), catalog=catalog,
                      user_text="我决定通宵", recent_strategies=[])
    assert "承认" in out.key_points[0]
    assert any("附和" in a for a in out.avoid)


def test_pinned_strategy_respected(catalog):
    out = apply_rules(plan("comfort"), P(), catalog=catalog, user_text="考砸了", recent_strategies=[],
                      pinned="disagree")
    assert out.primary == "disagree" and out.pinned


def test_voice_style_clamped_and_defaulted(catalog):
    loud = plan("comfort")
    loud.voice_style = VoiceStyle(speech_rate=80, loudness_rate=-50, instruction="激动")
    out = apply_rules(loud, P(), catalog=catalog, user_text="考砸了", recent_strategies=[])
    assert (out.voice_style.speech_rate, out.voice_style.loudness_rate) == (30, -30)
    assert any("温和区间" in n for n in out.rule_notes)

    empty = plan("comfort")
    empty.voice_style = VoiceStyle()
    out = apply_rules(empty, P(), catalog=catalog, user_text="考砸了", recent_strategies=[])
    assert out.voice_style.instruction == catalog.strategy("comfort").voice.instruction
