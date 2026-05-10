# app/main.py
from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Callable

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .config import Settings
from .logging_config import configure_logging
from .model_service import EmbeddingService
from .schemas import EmbeddingResponse, TextEmbeddingRequest

logger = logging.getLogger(__name__)


def create_app(
    service_factory: Callable[[Settings], EmbeddingService] | None = None,
) -> FastAPI:
    settings = Settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logger.info("app_starting | env=%s", settings.app_env)
        app.state.settings = settings
        app.state.embedding_service = (service_factory or EmbeddingService)(settings)
        yield
        app.state.embedding_service = None
        logger.info("app_stopped")

    app = FastAPI(title=settings.app_name, lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request, exc: RequestValidationError):
        # Chỉ log chi tiết, không echo chuỗi raw có thể lộ thông tin không cần thiết.
        logger.warning("validation_error | errors=%s", exc.errors())
        return JSONResponse(status_code=422, content={"detail": exc.errors()})

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request, exc: Exception):
        logger.exception("unhandled_exception")
        return JSONResponse(status_code=500, content={"detail": "internal_server_error"})

    @app.post("/embeddings/text", response_model=EmbeddingResponse)
    async def embed_text(payload: TextEmbeddingRequest):
        service: EmbeddingService = app.state.embedding_service
        try:
            vectors = service.embed_texts(
                texts=payload.texts,
                walk_type=payload.walk_type,
                normalize=payload.normalize,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return EmbeddingResponse(
            model_id=service.settings.model_id,
            device=service.device.type,
            dtype=str(service.load_dtype).replace("torch.", ""),
            dimension=service.output_dimension,
            count=len(vectors),
            embeddings=vectors,
        )

    @app.post("/embeddings/image")
    async def embed_image(
        files: list[UploadFile] = File(...),
        normalize: bool = Form(True),
        max_num_patches: int | None = Form(None),
    ):
        service: EmbeddingService = app.state.embedding_service

        if not files:
            raise HTTPException(status_code=400, detail="Không có file ảnh nào được gửi lên.")

        try:
            # FastAPI/Starlette cung cấp UploadFile với API async-friendly.
            payloads = [await file.read() for file in files]
            images = service.load_pil_images(payloads)
            vectors = service.embed_images(
                images=images,
                normalize=normalize,
                max_num_patches=max_num_patches,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Lỗi đọc hoặc xử lý ảnh: {exc}") from exc

        return {
            "model_id": service.settings.model_id,
            "device": service.device.type,
            "dtype": str(service.load_dtype).replace("torch.", ""),
            "dimension": service.output_dimension,
            "count": len(vectors),
            "filenames": [file.filename for file in files],
            "embeddings": vectors,
        }

    return app


app = create_app()

