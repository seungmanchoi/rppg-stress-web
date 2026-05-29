from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.ws import register_ws
from app.core.config import settings
from app.core.logging import configure_logging
from app.session.manager import SessionManager

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging()
    logger.info("Loading open-rppg model (this may take 10-30s on first run)...")
    from app.rppg.inference import InferenceEngine

    mgr = SessionManager(engine_factory=lambda: InferenceEngine())
    try:
        mgr.engine.warmup()
    except Exception as exc:
        logger.warning("Warm-up failed (non-fatal): %s", exc)
    app.state.session_manager = mgr
    register_ws(app, mgr)
    logger.info("Backend ready on :8000")
    yield


def create_app() -> FastAPI:
    app = FastAPI(title="rPPG Stress Web", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_app()
