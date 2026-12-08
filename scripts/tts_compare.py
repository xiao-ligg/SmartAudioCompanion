"""TTS 受控比较：固定文字 + 固定配音脚本，按顺序切换引擎渲染，算客观指标，生成盲听任务。

用法：
  # 用固定台词（data/tts_texts.yaml），比较四个本地引擎 + LLM 导演 / 规则导演
  .venv/bin/python scripts/tts_compare.py --texts data/tts_texts.yaml \\
      --engines qwen3_tts_custom,indextts25,voxcpm2,fish_s2 --directors llm,rules --asr
  # 用某次实验里各实例的回复
  .venv/bin/python scripts/tts_compare.py --from-exp main --limit 12 --engines indextts25,fish_s2
  # 只汇总（加上盲听评分）：
  .venv/bin/python scripts/tts_compare.py --report cmp_xxx
盲听：浏览器打开 /listen.html?c=<比较 id>。显存有限时引擎会被依次启动、停止（TTS_MAX_RESIDENT）。
"""

from __future__ import annotations

import argparse
from datetime import datetime

from eqrole.config import get_settings
from eqrole.eval.report import write_csv
from eqrole.eval.tts_compare import items_from_instances, items_from_yaml, run_comparison, summarize_comparison
from eqrole.server.app import build_pipeline


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--texts", help="固定台词文件（YAML）")
    ap.add_argument("--from-exp", help="使用某次 run_ab 实验（标签 exp:<id>）里的回复")
    ap.add_argument("--from-instance", help="使用某个实例的回复（逗号分隔多个）")
    ap.add_argument("--card", default="study_buddy")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--engines", default="qwen3_tts_custom,indextts25,voxcpm2,fish_s2")
    ap.add_argument("--directors", default="llm", help="llm,rules,plain")
    ap.add_argument("--voice", action="append", default=[], help="引擎=音色，例如 indextts25=xiaozhou_f，可重复")
    ap.add_argument("--asr", action="store_true", help="用千问 ASR 转写回来算字错误率")
    ap.add_argument("--ser", action="store_true", help="用 emotion2vec 识别输出音频的情绪（弱参考）")
    ap.add_argument("--name")
    ap.add_argument("--report", help="只汇总已有的比较")
    args = ap.parse_args()

    settings = get_settings()
    pipeline = build_pipeline(settings)
    cid = args.report
    if not cid:
        if args.texts:
            card_id, items = items_from_yaml(args.texts)
        elif args.from_exp or args.from_instance:
            ids = ([m["id"] for m in pipeline.store.list_instances(tag=f"exp:{args.from_exp}")] if args.from_exp
                   else args.from_instance.split(","))
            card_id, items = args.card, items_from_instances(pipeline, ids, args.limit)
        else:
            raise SystemExit("请用 --texts、--from-exp 或 --from-instance 指定文字来源")
        items = items[: args.limit] if args.limit else items
        voices = dict(v.split("=", 1) for v in args.voice)
        name = args.name or f"TTS 比较 {datetime.now():%m-%d %H:%M}"
        cid = run_comparison(pipeline, name=name, card_id=card_id, items=items, engines=args.engines.split(","),
                             directors=args.directors.split(","), voices=voices, asr=args.asr, ser=args.ser)
        pipeline.tts.supervisor.stop_all()
    rows, md = summarize_comparison(pipeline, cid)
    out = settings.exports_dir / f"tts_{cid}"
    write_csv(rows, out / "samples.csv")
    (out / "summary.md").write_text(f"# {cid}\n\n{md}\n", encoding="utf-8")
    print("\n" + md)
    print(f"\n已写入 {out}；盲听页面：/listen.html?c={cid}")


if __name__ == "__main__":
    main()
