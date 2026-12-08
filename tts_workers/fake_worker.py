"""测试用假 worker：按文字长度生成提示音（22.05kHz，带首尾静音），用来测试启停、适配器和后处理。

  python tts_workers/fake_worker.py --port 9199 [--load-delay 1.0]
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import parse_args, serve  # noqa: E402

SR = 22050
FREQ = {"tone_a": 220.0, "tone_b": 330.0}


def tone(text: str, freq: float, factor: float = 1.0) -> np.ndarray:
    chars = max(1, len("".join(text.split())))
    dur = 0.16 * chars * factor
    t = np.arange(int(SR * dur)) / SR
    env = 0.6 + 0.4 * np.sin(2 * np.pi * 4 * t)
    x = 0.25 * np.sin(2 * np.pi * freq * t) * env
    pad = np.zeros(int(SR * 0.2))
    return np.concatenate([pad, x, pad]).astype(np.float32)


def main() -> None:
    args = parse_args(9199, lambda ap: ap.add_argument("--load-delay", type=float, default=0.5))

    def load():
        time.sleep(args.load_delay)

    def synthesize(p: dict):
        voice = p.get("voice") or p.get("speaker") or "tone_a"
        x = tone(p.get("text", ""), FREQ.get(voice, 260.0), float(p.get("duration_factor", 1.0)))
        if p.get("nonverbal"):
            x = np.concatenate([0.05 * np.random.default_rng(0).standard_normal(int(SR * 0.15)).astype(np.float32), x])
        return x, SR

    def extra_routes(app, run_synth):
        from fastapi import Body

        @app.post("/design")
        def design(payload: dict = Body(...)):
            return run_synth(synthesize, payload)

    serve("fake", args, load, synthesize, extra_routes)


if __name__ == "__main__":
    main()
