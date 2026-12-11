"""对话脚本导出（Markdown）：角色实例信息 + 情境 + 逐轮对话，附声音证据、意图、策略、防护与记忆标注。

可直接作为最低目标中“提交角色卡及对话脚本”的素材。
"""

from __future__ import annotations

from ..cards import Catalog
from ..schemas import INTENT_LABELS, Instance, Variant

PROVIDER_ZH = {"qwen": "千问", "gemini": "Gemini"}
STAGE_ZH = {"understanding": "感知与策略规划", "generation": "生成回答", "memory": "记忆"}


def _models_note(inst: Instance, v: Variant) -> str:
    """本轮实际使用的模型；实例选了 Gemini 而这轮用的是千问时注明（评测时可剔除）。"""
    parts = []
    for stage in ("understanding", "generation"):
        model = v.models.get(stage)
        if not model:
            continue
        name = model.removeprefix("gemini:")
        fell_back = getattr(inst.llm, stage) == "gemini" and not model.startswith("gemini:")
        parts.append(f"{STAGE_ZH[stage]} {name}" + ("（Gemini 不可用，改用千问）" if fell_back else ""))
    return "；".join(parts)


GUARD_ACTION_ZH = {"cleaned": "自动整理了不适合朗读的格式", "rewritten": "检查未通过，已重写",
                   "fallback": "检查未通过，使用了兜底台词"}


def instance_to_markdown(inst: Instance, catalog: Catalog, *, annotate: bool = True) -> str:
    role = inst.card
    scenario = catalog.scenarios.get(inst.scenario_id or "")
    memory_name = {"layered": "分层记忆", "window": "仅最近原文"}[inst.memory_mode]
    lines = [f"# {inst.label}", "",
             f"- 角色：{role.name}（{role.identity}）",
             f"- 记忆：{memory_name}；TTS：`{inst.tts.engine}` / `{inst.tts.voice_id}`；"
             f"配音导演：{inst.tts.director}",
             "- 模型：" + "；".join(f"{STAGE_ZH[k]} {PROVIDER_ZH[getattr(inst.llm, k)]}" for k in STAGE_ZH),
             f"- 实例 ID：`{inst.id}`　创建时间：{inst.created_at}"]
    if inst.tags:
        lines.append(f"- 标签：{'、'.join(inst.tags)}")
    if scenario:
        lines += ["", "## 情境", f"**{scenario.title}**：{scenario.background}",
                  f"用户处境：{scenario.user_profile}" if scenario.user_profile else "",
                  f"目标：{scenario.goal}" if scenario.goal else ""]
    lines += ["", "## 角色卡摘要", role.persona, "",
              "说话风格：" + "；".join(role.speaking_style), "", "## 对话", ""]

    last_episode = 0
    for turn in inst.turns:
        v = turn.selected_variant()
        if turn.episode != last_episode:
            lines += [f"---", f"*（第 {turn.episode + 1} 次聊天，{turn.created_at[:16].replace('T', ' ')} UTC）*", ""]
            last_episode = turn.episode
        lines.append(f"**用户**：{turn.user_text}")
        if annotate:
            notes = []
            ev = turn.voice_evidence
            if ev and ev.available:
                tag = "（模拟）" if ev.simulated else ""
                notes.append(f"声音证据{tag}：" + "；".join(ev.observations))
            p = turn.perception
            if p:
                intents = "、".join(f"{INTENT_LABELS.get(i.label, i.label)} {i.confidence:.0%}" for i in p.intents)
                if intents:
                    notes.append(f"意图候选：{intents}{'（用户更正）' if p.corrected_by_user else ''}")
                if p.uncertainties:
                    notes.append("不确定：" + "；".join(p.uncertainties))
            if v and v.plan:
                sname = catalog.strategy(v.plan.primary).name
                notes.append(f"策略：{sname}" + (f"（{v.plan.rationale}）" if v.plan.rationale else ""))
                if v.plan.rule_notes:
                    notes.append("规则调整：" + "；".join(v.plan.rule_notes))
            if v and inst.llm.uses_gemini() and _models_note(inst, v):
                notes.append("模型：" + _models_note(inst, v))
            if v and v.memory_trace and v.memory_trace.items:
                notes.append("载入记忆：" + "；".join(f"{i.layer} {i.text}" for i in v.memory_trace.items[:6]))
            if v and v.guard and (v.guard.input.level != "safe" or v.guard.action in GUARD_ACTION_ZH):
                g = []
                if v.guard.input.level != "safe":
                    g.append(f"输入判定 {v.guard.input.level}（{'、'.join(v.guard.input.categories)}）")
                if v.guard.action in GUARD_ACTION_ZH:
                    g.append(GUARD_ACTION_ZH[v.guard.action])
                notes.append("防护：" + "；".join(g))
            for n in notes:
                lines.append(f"> {n}")
        if v:
            bubbles = v.bubbles()
            if len(bubbles) == 1:
                lines.append(f"**{role.name}**：{bubbles[0].say}")
            else:  # 多条消息：每条一行
                lines += [f"**{role.name}**（{i + 1}/{len(bubbles)}）：{b.say}" for i, b in enumerate(bubbles)]
            if v.note:
                lines.append(f"> 屏幕卡片（不朗读）：{v.note}")
            if annotate and v.speech_script:
                segs = "；".join(f"{f'[{sg.part + 1}]' if len(bubbles) > 1 else ''}「{sg.text}」{sg.style or sg.emotion}（强度 {sg.emotion_intensity:.1f}，语速 {sg.speed:.2f}"
                                 f"{f'，停顿 {sg.pause_after_ms}ms' if sg.pause_after_ms else ''}"
                                 f"{f'，{sg.nonverbal}' if sg.nonverbal else ''}）" for sg in v.speech_script.segments)
                lines.append(f"> 配音（{v.speech_script.director}）：{segs}")
            if annotate and len(turn.variants) > 1:
                lines.append(f"> 共 {len(turn.variants)} 个回复版本，此处为选定版本。")
        lines.append("")
    return "\n".join(x for x in lines if x is not None).strip() + "\n"
