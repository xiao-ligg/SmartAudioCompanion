"""A/B 对比实验：直接角色提示 vs 策略规划；分层记忆 vs 仅最近原文。

用法：
  .venv/bin/python scripts/run_ab.py                       # 全部情境，两种回应模式，分层记忆
  .venv/bin/python scripts/run_ab.py --limit 1 --judge     # 只跑 1 个情境，并做 LLM 评审
  .venv/bin/python scripts/run_ab.py --scenarios disagree_all_nighter,mixed_says_fine --judge --pairwise
  .venv/bin/python scripts/run_ab.py --scenarios memory_exam_followup --modes strategy \\
      --memory-modes layered,window --judge --pairwise   # 记忆对照实验
输出：runtime/exports/exp_<id>/results.csv、summary.md、runs.json；实例可在回放页按标签 exp:<id> 筛选。
"""

from __future__ import annotations

import argparse
import json

from eqrole.config import get_settings
from eqrole.eval.judge import compare_instances, judge_instance
from eqrole.eval.report import collect_rows, summarize, write_csv
from eqrole.eval.runner import run_experiment
from eqrole.server.app import build_pipeline


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenarios", help="逗号分隔的情境 id，默认全部")
    ap.add_argument("--modes", default="direct,strategy")
    ap.add_argument("--memory-modes", default="layered", help="layered,window")
    ap.add_argument("--card", help="角色卡 id，默认取情境里的第一个")
    ap.add_argument("--exp-id")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--synthesize", action="store_true", help="同时合成语音（便于做录屏/短剧）")
    ap.add_argument("--engines", help="逗号分隔的 TTS 引擎（每个引擎各建一个实例）；比较“怎么说”更推荐 tts_compare.py")
    ap.add_argument("--directors", help="llm,rules,plain（每种导演各建一个实例）")
    ap.add_argument("--judge", action="store_true", help="用 JUDGE_MODEL 逐轮分维度评分")
    ap.add_argument("--pairwise", action="store_true",
                    help="成对比较：同一记忆模式下 strategy vs direct；同一回应模式下 layered vs window")
    args = ap.parse_args()

    settings = get_settings()
    pipeline = build_pipeline(settings)
    exp = run_experiment(pipeline, scenario_ids=args.scenarios.split(",") if args.scenarios else None,
                         modes=args.modes.split(","), memory_modes=args.memory_modes.split(","), card_id=args.card,
                         exp_id=args.exp_id, limit=args.limit, synthesize=args.synthesize,
                         engines=args.engines.split(",") if args.engines else None,
                         directors=args.directors.split(",") if args.directors else None)
    exp_id = exp["exp_id"]

    if args.judge:
        for run in exp["runs"]:
            print(f"评审 {run['scenario_id']} · {run['mode']} · {run['memory_mode']} ……")
            judge_instance(pipeline, run["instance_id"])

    pairwise = []
    if args.pairwise:
        by_key = {(r["scenario_id"], r["mode"], r["memory_mode"]): r["instance_id"] for r in exp["runs"]}
        if args.engines or args.directors:
            print("注意：指定了多个引擎/导演时，成对比较只取每种配置的最后一个实例")
        pairs = []
        for (sc, mode, mem), iid in by_key.items():
            if mode == "strategy" and (sc, "direct", mem) in by_key:
                pairs.append((sc, "strategy", iid, "direct", by_key[(sc, "direct", mem)]))
            if mem == "layered" and (sc, mode, "window") in by_key:
                pairs.append((sc, "layered", iid, "window", by_key[(sc, mode, "window")]))
        for sc, name_a, a, name_b, b in pairs:
            print(f"成对比较 {sc}：{name_a} vs {name_b} ……")
            for r in compare_instances(pipeline, a, b):
                winner = {a: name_a, b: name_b}.get(r["winner"], "tie")
                pairwise.append({"scenario_id": sc, "pair": f"{name_a}-vs-{name_b}", **r, "winner_mode": winner})

    out_dir = settings.exports_dir / f"exp_{exp_id}"
    rows = collect_rows(pipeline.store, pipeline.catalog, exp_id)
    write_csv(rows, out_dir / "results.csv")
    md = summarize(rows, pairwise or None)
    (out_dir / "summary.md").write_text(f"# 实验 {exp_id}\n\n{md}\n", encoding="utf-8")
    (out_dir / "runs.json").write_text(json.dumps({**exp, "pairwise": pairwise}, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    print("\n" + md)
    print(f"\n已写入 {out_dir}；回放页可按标签 exp:{exp_id} 筛选。")


if __name__ == "__main__":
    main()
