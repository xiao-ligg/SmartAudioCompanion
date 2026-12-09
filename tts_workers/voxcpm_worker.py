"""VoxCPM2 worker（在 voxcpm 的环境里运行）。

  pip install voxcpm fastapi uvicorn
  python tts_workers/voxcpm_worker.py --port 9103 [--model openbmb/VoxCPM2]

请求（POST /synthesize）：{"text"（可带开头的 "(风格描述)"）, "reference_wav_path", "prompt_wav_path",
"prompt_text", "cfg_value", "inference_timesteps"}；输出 48kHz。
"""

from __future__ import annotations

import logging
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import filter_kwargs, parse_args, serve  # noqa: E402

log = logging.getLogger("tts-worker")
GEN_KEYS = ("text", "reference_wav_path", "prompt_wav_path", "prompt_text", "cfg_value", "inference_timesteps",
            "normalize", "denoise")


def main() -> None:
    args = parse_args(9103, lambda ap: ap.add_argument("--model", default="openbmb/VoxCPM2"))
    holder: dict = {}

    def load():
        from voxcpm import VoxCPM

        kwargs, _ = filter_kwargs(VoxCPM.from_pretrained, {"hf_model_id": args.model, "load_denoiser": False,
                                                          "device": args.device, "optimize": os.name != "nt"})
        holder["model"] = VoxCPM.from_pretrained(**kwargs)

    def synthesize(p: dict):
        model = holder["model"]
        kwargs, dropped = filter_kwargs(model.generate, {k: p[k] for k in GEN_KEYS if k in p})
        if dropped:
            log.warning("当前版本的 generate() 不支持这些参数，已忽略：%s", dropped)
        wav = model.generate(**kwargs)
        sr = int(getattr(getattr(model, "tts_model", None), "sample_rate", 48000))
        return np.asarray(wav, dtype=np.float32), sr

    serve("voxcpm2", args, load, synthesize)


if __name__ == "__main__":
    main()
