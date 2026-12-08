"""导出有声短剧 / 对话脚本。

用法：
  .venv/bin/python scripts/export_drama.py --instance i_xxx                  # WAV + Markdown 脚本
  .venv/bin/python scripts/export_drama.py --instance i_xxx --user-voice user_m
"""

from __future__ import annotations

import argparse

from eqrole.config import get_settings
from eqrole.export.drama import build_drama
from eqrole.export.script import instance_to_markdown
from eqrole.server.app import build_pipeline


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", required=True, help="角色实例 id（回放页可以看到）")
    ap.add_argument("--user-voice", help="用户台词使用的音色（没有原声时；默认取引擎清单里的 user_voice）")
    ap.add_argument("--gap", type=float, default=0.5, help="台词间隔（秒）")
    ap.add_argument("--no-audio", action="store_true", help="只导出脚本")
    args = ap.parse_args()

    settings = get_settings()
    pipeline = build_pipeline(settings)
    md_path = settings.exports_dir / f"{args.instance}_script.md"
    md_path.write_text(instance_to_markdown(pipeline.store.get_instance(args.instance), pipeline.catalog),
                       encoding="utf-8")
    print(f"脚本：{md_path}")
    if not args.no_audio:
        wav = build_drama(pipeline, args.instance, user_voice=args.user_voice, gap_s=args.gap)
        print(f"有声短剧：{wav}")


if __name__ == "__main__":
    main()
