# app/config.py
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal


@dataclass(slots=True)
class Settings:
    app_name: str = os.getenv("APP_NAME", "fgclip2-embedding-service")
    app_env: str = os.getenv("APP_ENV", "dev")
    log_level: str = os.getenv("LOG_LEVEL", "INFO")

    model_id: str = os.getenv("MODEL_ID", "qihoo360/fg-clip2-base")
    model_revision: str | None = os.getenv("MODEL_REVISION") or None

    device_pref: Literal["auto", "cuda", "cpu"] = os.getenv("DEVICE_PREF", "auto")  # type: ignore[assignment]
    torch_dtype: Literal["auto", "float16", "float32"] = os.getenv("TORCH_DTYPE", "auto")  # type: ignore[assignment]
    attn_implementation: str = os.getenv("ATTN_IMPLEMENTATION", "sdpa")

    text_default_walk_type: Literal["short", "long"] = os.getenv("TEXT_DEFAULT_WALK_TYPE", "short")  # type: ignore[assignment]
    text_max_length_short: int = int(os.getenv("TEXT_MAX_LENGTH_SHORT", "64"))
    text_max_length_long: int = int(os.getenv("TEXT_MAX_LENGTH_LONG", "196"))
    image_max_num_patches: int = int(os.getenv("IMAGE_MAX_NUM_PATCHES", "256"))

    max_batch_size: int = int(os.getenv("MAX_BATCH_SIZE", "32"))

    uvicorn_host: str = os.getenv("UVICORN_HOST", "0.0.0.0")
    uvicorn_port: int = int(os.getenv("UVICORN_PORT", "8000"))
    uvicorn_workers: int = int(os.getenv("UVICORN_WORKERS", "1"))
    uvicorn_limit_concurrency: int = int(os.getenv("UVICORN_LIMIT_CONCURRENCY", "32"))
    uvicorn_timeout_keep_alive: int = int(os.getenv("UVICORN_TIMEOUT_KEEP_ALIVE", "5"))

