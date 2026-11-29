"""FastAPI web app: ``uvicorn fermentation_analyzer.web.app:app``."""

from __future__ import annotations

import logging
import os
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from fermentation_analyzer import __version__
from fermentation_analyzer.config import Settings, get_settings
from fermentation_analyzer.jobs import Store
from fermentation_analyzer.web.routes import router

logger = logging.getLogger("fermentation_analyzer")
STATIC = Path(__file__).parent / "static"


def _engine_app():
    """The detection engine's own API, serving the bubble detector (single images)."""
    # app.main builds a default app on import; with its lab on, that imports the
    # engine's `training` package, which is not part of the installed distribution.
    os.environ.setdefault("DETECT_LAB_ENABLED", "false")
    from app.config import Settings as EngineSettings
    from app.main import create_app as create_engine_app

    from fermentation_analyzer.detection import OpenCVBubbleDetector

    engine_settings = EngineSettings(
        _env_file=None,
        backend="fermentation_analyzer.detection.opencv_bubbles:OpenCVBubbleDetector",
        model_weights="opencv-bubbles",
        model_version=f"fermentation-analyzer-{__version__}",
        target_classes=["bubble"],
        max_detections=5000,
        lab_enabled=False,
        warmup=False,
    )
    return create_engine_app(engine_settings, detector=OpenCVBubbleDetector())


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    engine = _engine_app() if settings.mount_engine else None

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.settings = settings
        app.state.store = Store(settings.data_dir, workers=settings.workers)
        async with AsyncExitStack() as stack:
            if engine is not None:  # mounted apps do not get lifespan events by themselves
                await stack.enter_async_context(engine.router.lifespan_context(engine))
            yield
        app.state.store.shutdown()

    app = FastAPI(
        title="Fermentation Bubble Analyzer",
        description="Detect, count and track gas bubbles in videos of fermenting liquids.",
        version=__version__,
        lifespan=lifespan,
    )
    app.include_router(router)
    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_methods=["*"],
            allow_headers=["*"],
        )
    if engine is not None:
        app.mount("/engine", engine, name="engine")
    app.mount("/", StaticFiles(directory=STATIC, html=True), name="ui")
    return app


def _default_app() -> FastAPI:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    return create_app()


app = _default_app()
