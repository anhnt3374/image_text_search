"""Environment-driven settings for the Qwen3-VL scoring service."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal


@dataclass(slots=True)
class Settings:
    app_name: str = os.getenv("APP_NAME", "qwen-vl-scoring-service")
    app_env: str = os.getenv("APP_ENV", "dev")
    log_level: str = os.getenv("LOG_LEVEL", "INFO")

    model_id: str = os.getenv("MODEL_ID", "Qwen/Qwen3-VL-2B-Instruct-FP8")
    model_revision: str | None = os.getenv("MODEL_REVISION") or None

    device_pref: Literal["auto", "cuda", "cpu"] = os.getenv("DEVICE_PREF", "auto")  # type: ignore[assignment]
    torch_dtype: Literal["auto", "bfloat16", "float16", "float32"] = os.getenv("TORCH_DTYPE", "auto")  # type: ignore[assignment]

    max_new_tokens: int = int(os.getenv("MAX_NEW_TOKENS", "8"))
    max_batch_size: int = int(os.getenv("MAX_BATCH_SIZE", "100"))
    image_download_timeout: float = float(os.getenv("IMAGE_DOWNLOAD_TIMEOUT", "30"))
    image_max_side: int = int(os.getenv("IMAGE_MAX_SIDE", "768"))

    uvicorn_host: str = os.getenv("UVICORN_HOST", "0.0.0.0")
    uvicorn_port: int = int(os.getenv("UVICORN_PORT", "8000"))
    uvicorn_workers: int = int(os.getenv("UVICORN_WORKERS", "1"))
    uvicorn_limit_concurrency: int = int(os.getenv("UVICORN_LIMIT_CONCURRENCY", "8"))
    uvicorn_timeout_keep_alive: int = int(os.getenv("UVICORN_TIMEOUT_KEEP_ALIVE", "5"))
