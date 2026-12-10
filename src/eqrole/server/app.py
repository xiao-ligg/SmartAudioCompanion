"""FastAPI 应用工厂。

启动：uvicorn eqrole.server.app:create_app --factory --port 8000
   或：python -m eqrole.server
"""

from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from ..agent.pipeline import Pipeline, PipelineError
from ..cards import Catalog, CatalogError
from ..config import Settings, get_settings
from ..llm.client import LLMError, LLMUnavailable
from ..speech.base import SpeechError
from ..store import NotFound, Store
from .routes import router

log = logging.getLogger("eqrole")


class WebFiles(StaticFiles):
    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


def build_pipeline(settings: Settings) -> Pipeline:
    return Pipeline(settings, Catalog(settings.data_path), Store(settings.db_path))


def create_app(pipeline: Optional[Pipeline] = None) -> FastAPI:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    pipeline = pipeline or build_pipeline(get_settings())
    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        if pipeline._tts is not None:  # 主程序退出时停止它启动的 TTS worker，释放显存
            pipeline.tts.supervisor.stop_all()

    app = FastAPI(title="语音陪伴助手", version="0.3.0", lifespan=lifespan)
    app.state.pipeline = pipeline
    if pipeline.settings.ser_provider != "none" or pipeline.settings.guard_provider == "qwen3guard":
        threading.Thread(target=pipeline.warmup, name="model-warmup", daemon=True).start()

    if pipeline.settings.tts_idle_min > 0:
        pipeline.tts.supervisor.start_reaper()


    def _err(status: int, msg: str) -> JSONResponse:
        return JSONResponse({"detail": msg}, status_code=status)

    @app.exception_handler(NotFound)
    async def _not_found(_: Request, e: NotFound):
        return _err(404, str(e.args[0] if e.args else e))

    @app.exception_handler(CatalogError)
    async def _catalog(_: Request, e: CatalogError):
        return _err(404, str(e))

    @app.exception_handler(PipelineError)
    async def _pipeline(_: Request, e: PipelineError):
        return _err(400, str(e))

    @app.exception_handler(LLMUnavailable)
    async def _unavailable(_: Request, e: LLMUnavailable):
        return _err(503, str(e))

    @app.exception_handler(LLMError)
    async def _llm(_: Request, e: LLMError):
        log.exception("LLM 错误")
        return _err(502, f"LLM 调用失败：{e}")

    @app.exception_handler(SpeechError)
    async def _speech(_: Request, e: SpeechError):
        log.exception("语音服务错误")
        return _err(502, str(e))

    app.include_router(router, prefix="/api")
    app.mount("/audio", StaticFiles(directory=pipeline.settings.audio_dir), name="audio")
    app.mount("/js/v2", WebFiles(directory=pipeline.settings.web_path / "js"), name="web-js")
    app.mount("/", WebFiles(directory=pipeline.settings.web_path, html=True), name="web")
    return app
