from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Callable

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .config import Settings
from .logging_config import configure_logging
from .preprocess import fetch_and_preprocess
from .qwen_service import QwenScoringService
from .schemas import ScoreRequest, ScoreResponse

logger = logging.getLogger(__name__)


def create_app(
    service_factory: Callable[[Settings], QwenScoringService] | None = None,
) -> FastAPI:
    settings = Settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logger.info("app_starting | env=%s model=%s", settings.app_env, settings.model_id)
        app.state.settings = settings
        app.state.qwen = (service_factory or QwenScoringService)(settings)
        yield
        app.state.qwen = None
        logger.info("app_stopped")

    app = FastAPI(title=settings.app_name, lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request, exc):
        logger.warning("validation_error | errors=%s", exc.errors())
        return JSONResponse(status_code=422, content={"detail": exc.errors()})

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request, exc):
        logger.exception("unhandled_exception")
        return JSONResponse(status_code=500, content={"detail": "internal_server_error"})

    @app.get("/healthz")
    async def healthz():
        return {"status": "ok", "model_id": settings.model_id}

    @app.post("/score", response_model=ScoreResponse)
    async def score(payload: ScoreRequest):
        qwen: QwenScoringService = app.state.qwen
        if qwen is None:
            raise HTTPException(status_code=503, detail="qwen service not ready")

        images = []
        errors: list[str | None] = []
        for url in payload.image_urls:
            try:
                images.append(
                    fetch_and_preprocess(
                        url,
                        timeout=settings.image_download_timeout,
                        max_side=settings.image_max_side,
                    )
                )
                errors.append(None)
            except (httpx.HTTPError, OSError, ValueError) as exc:
                logger.warning("image_fetch_failed | url=%s exc=%s", url, exc)
                images.append(None)
                errors.append(f"{type(exc).__name__}: {exc}")

        ok_idx = [i for i, im in enumerate(images) if im is not None]
        scores: list[float] = [0.0] * len(images)
        if ok_idx:
            ok_images = [images[i] for i in ok_idx]
            try:
                ok_scores = qwen.score(payload.query, ok_images)
            except Exception as exc:  # noqa: BLE001 - bubble up as 500
                logger.exception("scoring_failed")
                raise HTTPException(status_code=500, detail=f"scoring_failed: {exc}") from exc
            for i, s in zip(ok_idx, ok_scores):
                scores[i] = float(s)

        return ScoreResponse(
            model_id=settings.model_id,
            device=qwen.device.type,
            count=len(scores),
            scores=scores,
            errors=errors,
        )

    return app


app = create_app()
