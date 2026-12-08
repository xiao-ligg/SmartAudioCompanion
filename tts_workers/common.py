"""worker 公共骨架（只依赖 numpy、fastapi、uvicorn 和标准库，方便装进各引擎的环境）。"""

from __future__ import annotations

import argparse
import inspect
import io
import logging
import threading
import time
import traceback
import wave
from typing import Callable

import numpy as np

log = logging.getLogger("tts-worker")


def wav_bytes(x: np.ndarray, sr: int) -> bytes:
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    pcm = (np.clip(x, -1.0, 1.0) * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sr))
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def read_wav_file(path: str) -> tuple[np.ndarray, int]:
    with wave.open(path, "rb") as w:
        sr, n, ch, width = w.getframerate(), w.getnframes(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(n)
    if width == 2:
        x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 4:
        x = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"不支持的 WAV 位深：{width * 8}")
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return x, sr


def filter_kwargs(fn: Callable, kwargs: dict) -> tuple[dict, list[str]]:
    """只保留函数签名里有的参数（不同版本的引擎参数可能不同），返回（保留的, 去掉的参数名）。"""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return kwargs, []
    if any(p.kind == p.VAR_KEYWORD for p in params.values()):
        return kwargs, []
    kept = {k: v for k, v in kwargs.items() if k in params}
    return kept, [k for k in kwargs if k not in params]


def parse_args(default_port: int, extra: Callable[[argparse.ArgumentParser], None] | None = None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=default_port)
    ap.add_argument("--device", default="cuda:0")
    if extra:
        extra(ap)
    return ap.parse_args()


def serve(engine: str, args, load: Callable[[], None], synthesize: Callable[[dict], tuple[np.ndarray, int]],
          extra_routes: Callable | None = None, info: Callable[[], dict] | None = None) -> None:
    """后台线程加载模型；加载完成前 /health 返回 503。"""
    import uvicorn
    from fastapi import Body, FastAPI
    from fastapi.responses import JSONResponse, Response

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ready = threading.Event()
    state = {"error": None, "load_s": None}
    lock = threading.Lock()

    def _load():
        t0 = time.perf_counter()
        try:
            load()
            state["load_s"] = round(time.perf_counter() - t0, 1)
            log.info("%s 模型加载完成（%.1fs）", engine, state["load_s"])
            ready.set()
        except Exception as e:  # noqa: BLE001
            state["error"] = f"{type(e).__name__}: {e}"
            log.error("%s 模型加载失败：\n%s", engine, traceback.format_exc())

    threading.Thread(target=_load, daemon=True).start()
    app = FastAPI(title=f"{engine} worker")

    @app.get("/health")
    def health():
        body = {"engine": engine, "ready": ready.is_set(), "load_s": state["load_s"], "error": state["error"],
                **(info() if info and ready.is_set() else {})}
        return JSONResponse(body, status_code=200 if ready.is_set() else 503)

    def run_synth(fn, payload):
        if not ready.wait(timeout=600):
            return JSONResponse({"detail": state["error"] or "模型还在加载"}, status_code=503)
        with lock:
            t0 = time.perf_counter()
            try:
                x, sr = fn(payload)
            except Exception as e:  # noqa: BLE001
                log.error("合成失败：\n%s", traceback.format_exc())
                return JSONResponse({"detail": f"{type(e).__name__}: {e}"}, status_code=500)
            ms = int((time.perf_counter() - t0) * 1000)
        return Response(wav_bytes(x, sr), media_type="audio/wav",
                        headers={"X-Sample-Rate": str(sr), "X-Infer-Ms": str(ms)})

    @app.post("/synthesize")
    def synthesize_route(payload: dict = Body(...)):
        return run_synth(synthesize, payload)

    if extra_routes:
        extra_routes(app, run_synth)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
