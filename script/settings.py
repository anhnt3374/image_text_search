"""Indexing-script settings, env-driven (mirrors fg-clip-2/app/config.py pattern)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal


@dataclass(slots=True)
class Settings:
    milvus_host: str = os.getenv("MILVUS_HOST", "localhost")
    milvus_port: int = int(os.getenv("MILVUS_PORT", "19530"))
    milvus_collection: str = os.getenv("MILVUS_COLLECTION", "cliparts")

    csv_path: str = os.getenv("CSV_PATH", "../product.csv")
    store_name: str = os.getenv("STORE_NAME", "Sample User")
    batch_size: int = int(os.getenv("BATCH_SIZE", "16"))

    download_timeout: int = int(os.getenv("DOWNLOAD_TIMEOUT", "15"))
    download_retries: int = int(os.getenv("DOWNLOAD_RETRIES", "2"))
    download_delay_ms: int = int(os.getenv("DOWNLOAD_DELAY_MS", "150"))
    download_delay_jitter_ms: int = int(os.getenv("DOWNLOAD_DELAY_JITTER_MS", "50"))

    # Forwarded to fg-clip-2's Settings via env (since EmbeddingService reads os.getenv)
    model_id: str = os.getenv("MODEL_ID", "qihoo360/fg-clip2-base")
    device_pref: Literal["auto", "cuda", "cpu"] = os.getenv("DEVICE_PREF", "cuda")  # type: ignore[assignment]

    @property
    def csv_abs_path(self) -> Path:
        p = Path(self.csv_path)
        if p.is_absolute():
            return p
        return (Path(__file__).resolve().parent / p).resolve()
