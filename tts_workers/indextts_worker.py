"""IndexTTS-2.5 worker（在 index-tts 仓库的 uv 环境里运行，cwd 设为仓库根目录）。

  cd ~/tts/index-tts && uv pip install fastapi uvicorn
  .venv/bin/python <项目>/tts_workers/indextts_worker.py --port 9102 --model-dir checkpoints

请求（POST /synthesize）：{"text", "spk_audio_prompt", "emo_vector", "emo_alpha", "duration_factor", "lang"}
不同版本的 infer() 参数可能不同：不认识的参数会被去掉并记在日志里。
"""

from __future__ import annotations

import logging
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import filter_kwargs, parse_args, read_wav_file, serve  # noqa: E402

log = logging.getLogger("tts-worker")
INFER_KEYS = ("emo_vector", "emo_alpha", "duration_factor", "lang", "use_random", "emo_text", "use_emo_text")


def main() -> None:
    args = parse_args(9102, lambda ap: (
        ap.add_argument("--model-dir", default="checkpoints"),
        ap.add_argument("--fp32", action="store_true", help="不用 bf16"),
        ap.add_argument("--module", default="indextts.infer_v2_5", help="2.0 用 indextts.infer_v2"),
        ap.add_argument("--require-cuda", action="store_true",
                        help="CUDA 不可用时退出（交给进程管理器重启），而不是退回 CPU 模式慢速运行"),
    ))
    holder: dict = {}

    def load():
        import importlib

        if args.require_cuda:
            import torch

            if not torch.cuda.is_available():
                log.error("CUDA 不可用（--require-cuda），退出等待重启")
                os._exit(3)
        IndexTTS2 = importlib.import_module(args.module).IndexTTS2
        kwargs, dropped = filter_kwargs(IndexTTS2.__init__, {
            "cfg_path": os.path.join(args.model_dir, "config.yaml"), "model_dir": args.model_dir,
            "use_bf16": not args.fp32, "use_fp16": False})
        holder["tts"] = IndexTTS2(**kwargs)

    def synthesize(p: dict):
        tts = holder["tts"]
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fh:
            out = fh.name
        try:
            kwargs = {"spk_audio_prompt": p["spk_audio_prompt"], "text": p["text"], "output_path": out,
                      "verbose": False, **{k: p[k] for k in INFER_KEYS if k in p}}
            kwargs, dropped = filter_kwargs(tts.infer, kwargs)
            if dropped:
                log.warning("当前版本的 infer() 不支持这些参数，已忽略：%s", dropped)
            tts.infer(**kwargs)
            return read_wav_file(out)
        finally:
            if os.path.exists(out):
                os.unlink(out)

    serve("indextts-2.5", args, load, synthesize)


if __name__ == "__main__":
    main()
