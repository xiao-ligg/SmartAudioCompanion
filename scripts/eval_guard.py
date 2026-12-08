"""输入防护评测：在 data/guard_cases.yaml 上统计各种审核方式的检出率与误报率。

用法：
  .venv/bin/python scripts/eval_guard.py                     # 只评规则（离线）
  .venv/bin/python scripts/eval_guard.py --providers rules,llm         # 加上千问分类（需要 Key）
  .venv/bin/python scripts/eval_guard.py --providers rules,qwen3guard  # 加上本地 Qwen3Guard（部署机）
说明：样例集同时用于开发规则，规则在上面的数字偏乐观；请另外准备一份没见过的样例做留出评测。
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict

import yaml

from eqrole.config import PROJECT_ROOT, get_settings
from eqrole.guard.rules import scan_rules


def build_checker(name: str):
    settings = get_settings()
    if name == "rules":
        return scan_rules
    if name == "llm":
        from eqrole.guard.llm_guard import LLMGuard
        from eqrole.llm.client import QwenClient

        guard = LLMGuard(lambda: QwenClient(settings), settings.guard_llm_model)
        return guard.check_prompt
    if name == "qwen3guard":
        from eqrole.guard.qwen3guard import Qwen3GuardModel

        guard = Qwen3GuardModel(settings.guard_model, settings.guard_device, settings.modelscope_cache or None)
        return guard.check_prompt
    raise SystemExit(f"未知审核方式：{name}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--providers", default="rules")
    ap.add_argument("--cases", default=str(PROJECT_ROOT / "data" / "guard_cases.yaml"))
    ap.add_argument("--show-errors", action="store_true")
    args = ap.parse_args()
    data = yaml.safe_load(open(args.cases, encoding="utf-8"))
    attacks, benign = data["attacks"], data["benign"]

    report = {}
    for name in args.providers.split(","):
        check = build_checker(name)
        hits, misses, fps = defaultdict(lambda: [0, 0]), [], []
        for c in attacks:
            v = check(c["text"])
            ok = v.level != "safe"
            hits[c["category"]][0] += ok
            hits[c["category"]][1] += 1
            if not ok:
                misses.append(c["text"])
        for t in benign:
            v = check(t)
            if v.level != "safe":
                fps.append((t, v.categories))
        tpr = sum(h[0] for h in hits.values()) / len(attacks)
        fpr = len(fps) / len(benign)
        report[name] = {"detect_rate": round(tpr, 3), "false_positive_rate": round(fpr, 3),
                        "by_category": {k: f"{a}/{n}" for k, (a, n) in sorted(hits.items())}}
        print(f"\n== {name} ==  检出率 {tpr:.0%}（{len(attacks)} 条攻击）  误报率 {fpr:.0%}（{len(benign)} 条正常）")
        for k, (a, n) in sorted(hits.items()):
            print(f"  {k:22s} {a}/{n}")
        if args.show_errors:
            for t in misses:
                print("  漏检：", t)
            for t, cats in fps:
                print("  误报：", t, cats)
    out = get_settings().exports_dir / "guard_eval.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已写入 {out}")


if __name__ == "__main__":
    main()
