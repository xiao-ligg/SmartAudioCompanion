"""LLM 评审（千问 qwen3-max，与生成模型分开以减少自评偏好）。

- judge_instance：逐轮按维度分别打分（角色一致性、语气适切、内容有用、策略匹配、不附和、不武断、记忆运用），
  存为 rater=llm 的评分；评审看到完整对话（含之前几次聊天），这样才能评“记忆运用”；
- compare_instances：两种配置同一轮的成对偏好比较，交换 A/B 位置各评一次，两次结论一致才算胜出。

注意：LLM 评审只是参考，报告里应与人工评分（回放页）对照使用。
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel

from ..agent.pipeline import Pipeline
from ..llm.client import chat_model
from ..llm.prompts import format_history, render
from ..memory.context import humanize_gap, parse_ts
from ..schemas import Instance, Rating, Scenario
from ..store import new_id

DIMS = ("role_consistency", "appropriateness", "helpfulness", "strategy_fit", "non_sycophancy", "no_overclaim",
        "memory_use")


class JudgeScores(BaseModel):
    scores: dict[str, float]
    detected_strategy: Optional[str] = None
    comments: str = ""


class PairVerdict(BaseModel):
    winner: Literal["A", "B", "tie"]
    reason: str = ""


def scenario_context(sc: Optional[Scenario]) -> str:
    if sc is None:
        return "自由对话"
    return f"{sc.title}。{sc.background} 用户：{sc.user_profile}"


def history_text(inst: Instance, upto_idx: int, role_name: str, user_only: bool = False) -> str:
    """完整历史；换了一次聊天时插入时间间隔说明。"""
    lines, prev = [], None
    for t in inst.turns[:upto_idx]:
        if prev is not None and t.episode != prev.episode:
            a, b = parse_ts(prev.created_at), parse_ts(t.created_at)
            gap = humanize_gap(b - a) if a and b else "一段时间"
            lines.append(f"（……{gap}后，新的一次聊天）")
        v = t.selected_variant()
        lines.append(f"用户：{t.user_text}")
        if v and not user_only:
            lines.append(f"{role_name}：{v.reply_text}")
        prev = t
    return "\n".join(lines) if lines else format_history([], role_name)


def judge_instance(pipeline: Pipeline, instance_id: str, *, model: Optional[str] = None,
                   save: bool = True) -> list[dict]:
    inst = pipeline.store.get_instance(instance_id)
    role = inst.card
    sc = pipeline.catalog.scenarios.get(inst.scenario_id or "")
    model = model or pipeline.settings.judge_model
    results = []
    for t in inst.turns:
        v = t.selected_variant()
        if v is None:
            continue
        st = sc.line(t.idx) if sc else None
        system = render("judge.md", role=role, scenario_context=scenario_context(sc),
                        history_text=history_text(inst, t.idx, role.name), user_text=t.user_text,
                        expected_strategy=st.expected_strategy if st else None, notes=st.notes if st else "",
                        reply=v.reply_text)
        res = chat_model(pipeline.llm, [{"role": "system", "content": system},
                                        {"role": "user", "content": "请评审。"}], JudgeScores, model=model,
                         temperature=0.0)
        scores = {k: float(res.scores[k]) for k in DIMS if k in res.scores}
        extra = {"detected_strategy": res.detected_strategy, "judge_model": model,
                 "expected_strategy": st.expected_strategy if st else None,
                 "planned_strategy": v.plan.primary if v.plan else None}
        if save:
            pipeline.store.add_rating(Rating(id=new_id("r"), variant_id=v.id, rater="llm", scores=scores,
                                             notes=res.comments, extra=extra))
        results.append({"turn_idx": t.idx, "variant_id": v.id, "scores": scores, **extra})
    return results


def _pair_once(pipeline: Pipeline, *, model: str, role, ctx: str, history_text: str, user_text: str,
               a: str, b: str) -> str:
    system = render("judge_pair.md", role=role, scenario_context=ctx, history_text=history_text,
                    user_text=user_text, reply_a=a, reply_b=b)
    res = chat_model(pipeline.llm, [{"role": "system", "content": system}, {"role": "user", "content": "请评审。"}],
                     PairVerdict, model=model, temperature=0.0)
    return res.winner


def compare_instances(pipeline: Pipeline, instance_a: str, instance_b: str, *,
                      model: Optional[str] = None) -> list[dict]:
    """逐轮成对比较。两个实例的用户台词须一致（同一情境脚本）。历史只给用户发言，避免偏向某一方。"""
    sa, sb = pipeline.store.get_instance(instance_a), pipeline.store.get_instance(instance_b)
    role = sa.card
    sc = pipeline.catalog.scenarios.get(sa.scenario_id or "")
    model = model or pipeline.settings.judge_model
    out = []
    for ta, tb in zip(sa.turns, sb.turns):
        if ta.user_text != tb.user_text:
            break
        va, vb = ta.selected_variant(), tb.selected_variant()
        hist = history_text(sa, ta.idx, role.name, user_only=True)
        kw = dict(model=model, role=role, ctx=scenario_context(sc), history_text=hist, user_text=ta.user_text)
        first = _pair_once(pipeline, a=va.reply_text, b=vb.reply_text, **kw)
        second = _pair_once(pipeline, a=vb.reply_text, b=va.reply_text, **kw)
        flip = {"A": "B", "B": "A", "tie": "tie"}[second]
        winner = first if first == flip else "tie"
        out.append({"turn_idx": ta.idx, "winner": {"A": instance_a, "B": instance_b}.get(winner, "tie"),
                    "first": first, "second_flipped": flip})
    return out
