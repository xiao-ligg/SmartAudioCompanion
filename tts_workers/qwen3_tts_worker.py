"""Qwen3-TTS 1.7B worker（在 qwen-tts 的环境里运行）。

  pip install -U qwen-tts fastapi uvicorn
  python tts_workers/qwen3_tts_worker.py --port 9101 --models custom,base [--model-root ~/tts/models]

请求（POST /synthesize）：
  {"mode": "custom", "text", "language", "speaker", "instruct"}          CustomVoice：预设音色 + 风格指令
  {"mode": "clone", "text", "language", "ref_audio", "ref_text"}          Base：参考音频克隆（无风格指令）
POST /design：{"text", "language", "instruct"}                             VoiceDesign：按描述生成音色（做音色库用）
Blackwell（RTX 50 系）上 flash-attn 编译风险高，默认 --attn sdpa。
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import parse_args, serve  # noqa: E402

MODEL_IDS = {"custom": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", "base": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
             "design": "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"}
GEN_KEYS = ("max_new_tokens", "top_p", "top_k", "temperature", "repetition_penalty")


def main() -> None:
    args = parse_args(9101, lambda ap: (
        ap.add_argument("--models", default="custom,base", help="启动时加载的模型：custom,base,design"),
        ap.add_argument("--model-root", default="", help="本地模型目录（里面是各模型名的子目录）；为空则按模型 ID 下载"),
        ap.add_argument("--attn", default="sdpa", help="sdpa / flash_attention_2"),
    ))
    import torch
    from qwen_tts import Qwen3TTSModel

    models: dict = {}
    prompts: dict = {}

    def path_for(kind: str) -> str:
        mid = MODEL_IDS[kind]
        if args.model_root:
            local = os.path.join(os.path.expanduser(args.model_root), mid.split("/")[-1])
            if os.path.isdir(local):
                return local
        return mid

    def get(kind: str):
        if kind not in models:
            models[kind] = Qwen3TTSModel.from_pretrained(path_for(kind), device_map=args.device,
                                                         dtype=torch.bfloat16, attn_implementation=args.attn)
        return models[kind]

    def load():
        for kind in [k.strip() for k in args.models.split(",") if k.strip()]:
            get(kind)

    def gen_kwargs(p: dict) -> dict:
        return {k: v for k, v in (p.get("params") or {}).items() if k in GEN_KEYS}

    def synthesize(p: dict):
        mode, text, lang = p.get("mode", "custom"), p["text"], p.get("language", "Chinese")
        if mode == "custom":
            wavs, sr = get("custom").generate_custom_voice(text=text, language=lang, speaker=p["speaker"],
                                                           instruct=p.get("instruct") or "", **gen_kwargs(p))
        elif mode == "clone":
            key = (p["ref_audio"], os.path.getmtime(p["ref_audio"]), p.get("ref_text", ""))
            if key not in prompts:
                prompts[key] = get("base").create_voice_clone_prompt(ref_audio=p["ref_audio"],
                                                                     ref_text=p.get("ref_text") or None)
            wavs, sr = get("base").generate_voice_clone(text=text, language=lang, voice_clone_prompt=prompts[key],
                                                        **gen_kwargs(p))
        elif mode == "design":
            wavs, sr = get("design").generate_voice_design(text=text, language=lang, instruct=p["instruct"],
                                                           **gen_kwargs(p))
        else:
            raise ValueError(f"未知 mode：{mode}")
        return np.asarray(wavs[0], dtype=np.float32), int(sr)

    def extra_routes(app, run_synth):
        from fastapi import Body

        @app.post("/design")
        def design(payload: dict = Body(...)):
            return run_synth(synthesize, {**payload, "mode": "design"})

    serve("qwen3-tts", args, load, synthesize, extra_routes,
          info=lambda: {"loaded": sorted(models), "cached_voices": len(prompts)})


if __name__ == "__main__":
    main()
