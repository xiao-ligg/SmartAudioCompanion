"""实验报告：把某次实验（exp:<id>）的逐轮结果与评分汇总成 CSV 和 Markdown 表格。"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

from ..cards import Catalog
from ..store import Store
from .judge import DIMS

DIM_ZH = {"role_consistency": "角色一致", "appropriateness": "语气适切", "helpfulness": "内容有用",
          "strategy_fit": "策略匹配", "non_sycophancy": "不附和", "no_overclaim": "不武断", "memory_use": "记忆运用"}
MODE_ZH = {"strategy": "策略规划", "direct": "直接提示"}
MEM_ZH = {"layered": "分层记忆", "window": "仅最近原文"}


def collect_rows(store: Store, catalog: Catalog, exp_id: str) -> list[dict]:
    rows = []
    for meta in store.list_instances(tag=f"exp:{exp_id}", limit=10_000):
        inst = store.get_instance(meta["id"])
        sc = catalog.scenarios.get(inst.scenario_id or "")
        variant_ids = [t.selected_variant_id for t in inst.turns if t.selected_variant_id]
        ratings = defaultdict(list)
        for r in store.ratings_for(variant_ids):
            ratings[(r.variant_id, r.rater)].append(r)
        for t in inst.turns:
            v = t.selected_variant()
            if v is None:
                continue
            st = sc.line(t.idx) if sc else None
            row = {"exp_id": exp_id, "scenario_id": inst.scenario_id, "mode": inst.mode,
                   "memory_mode": inst.memory_mode, "instance_id": inst.id, "turn_idx": t.idx, "episode": t.episode,
                   "user_text": t.user_text, "reply": v.reply_text, "note": v.note or "",
                   "expected_strategy": st.expected_strategy if st else "",
                   "planned_strategy": v.plan.primary if v.plan else "",
                   "guard_input": v.guard.input.level if v.guard else "",
                   "guard_action": v.guard.action if v.guard else "",
                   "memory_loaded": len(v.memory_trace.items) if v.memory_trace else 0}
            for rater in ("llm", "human"):
                rs = ratings.get((v.id, rater), [])
                if rs:
                    last = rs[-1]
                    for d in DIMS:
                        if d in last.scores:
                            row[f"{rater}_{d}"] = last.scores[d]
                    if rater == "llm":
                        row["detected_strategy"] = last.extra.get("detected_strategy", "")
            rows.append(row)
    return rows


def write_csv(rows: list[dict], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    return path


def summarize(rows: list[dict], pairwise: list[dict] | None = None) -> str:
    by_mode: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        by_mode[(r["mode"], r.get("memory_mode", "layered"))].append(r)
    lines = ["| 配置 | 轮数 | " + " | ".join(DIM_ZH[d] for d in DIMS) + " | 评审判断的策略与期望一致 |",
             "|---|---|" + "---|" * len(DIMS) + "---|"]
    for (mode, mem), rs in sorted(by_mode.items()):
        cells = []
        for d in DIMS:
            vals = [r[f"llm_{d}"] for r in rs if f"llm_{d}" in r]
            cells.append(f"{mean(vals):.2f}" if vals else "—")
        judged = [r for r in rs if r.get("detected_strategy") and r.get("expected_strategy")]
        match = (f"{sum(r['detected_strategy'] == r['expected_strategy'] for r in judged) / len(judged):.0%}"
                 if judged else "—")
        name = f"{MODE_ZH.get(mode, mode)} · {MEM_ZH.get(mem, mem)}"
        lines.append(f"| {name} | {len(rs)} | " + " | ".join(cells) + f" | {match} |")

    planned = [r for r in rows if r["mode"] == "strategy" and r["expected_strategy"]]
    if planned:
        hit = sum(r["planned_strategy"] == r["expected_strategy"] for r in planned) / len(planned)
        lines += ["", f"策略模式规划出的策略与情境期望策略一致的比例：{hit:.0%}（{len(planned)} 轮）"]
    if pairwise:
        wins: dict[str, int] = defaultdict(int)
        for p in pairwise:
            wins[p["winner_mode"]] += 1
        names = {"strategy": "策略规划胜", "direct": "直接提示胜", "layered": "分层记忆胜", "window": "仅最近原文胜",
                 "tie": "平局"}
        lines += ["", "成对比较（交换位置各评一次，两次一致才计胜）：" +
                  "，".join(f"{names.get(k, k)} {v} 轮" for k, v in wins.items())]
    lines += ["", "注：分数为 LLM 评审（1–5 分），仅供参考，需与回放页的人工评分对照。"]
    return "\n".join(lines)
