"""Indexing CLI: download → preprocess → embed (GPU) → Milvus upsert.

Usage:
  python index.py --csv ../product.csv [--rebuild] [--limit N] [--batch-size B]
"""
from __future__ import annotations

import argparse
import csv
import io
import logging
import os
import random
import sys
import time
from pathlib import Path
from typing import Iterable

import requests
from PIL import Image
from dotenv import load_dotenv

# Load .env from script/ before any settings module touches os.getenv.
load_dotenv(Path(__file__).resolve().parent / ".env")

# Make fg-clip-2/app importable WITHOUT touching shell PYTHONPATH.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "fg-clip-2"))

from app.config import Settings as FgclipSettings  # noqa: E402
from app.model_service import EmbeddingService  # noqa: E402

from settings import Settings  # noqa: E402
from milvus_client import (  # noqa: E402
    connect,
    ensure_collection,
    query_existing_ids,
    upsert_rows,
)
from preprocess import (  # noqa: E402
    composite_over_gray,
    crop_to_content_ignore_solid_bg,
    detect_needs_bg_replace,
    enhance_after_crop,
)

logger = logging.getLogger("index")


def _setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )


def _read_csv(path: Path, limit: int | None) -> list[dict]:
    rows: list[dict] = []
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
            if limit and len(rows) >= limit:
                break
    return rows


def _download(url: str, settings: Settings) -> bytes | None:
    """Download with throttle + retries. Returns None on persistent failure."""
    backoff = 1.0
    for attempt in range(settings.download_retries + 1):
        try:
            r = requests.get(url, timeout=settings.download_timeout, stream=True)
        except requests.RequestException as exc:
            logger.warning("download_error | url=%s attempt=%s exc=%s", url, attempt, exc)
            if attempt >= settings.download_retries:
                return None
            time.sleep(backoff)
            backoff *= 2
            continue

        if r.status_code == 200:
            return r.content

        if r.status_code == 429 or 500 <= r.status_code < 600:
            logger.warning("download_retryable | url=%s status=%s attempt=%s", url, r.status_code, attempt)
            if attempt >= settings.download_retries:
                return None
            time.sleep(backoff)
            backoff *= 2
            continue

        # Non-retryable 4xx
        logger.warning("download_failed | url=%s status=%s", url, r.status_code)
        return None
    return None


def _polite_sleep(settings: Settings) -> None:
    base = settings.download_delay_ms / 1000.0
    jitter = random.uniform(-settings.download_delay_jitter_ms, settings.download_delay_jitter_ms) / 1000.0
    delay = max(0.0, base + jitter)
    if delay > 0:
        time.sleep(delay)


def _preprocess_image(raw: bytes) -> Image.Image:
    """RGBA → maybe composite over gray → crop → enhance → RGB."""
    rgba = Image.open(io.BytesIO(raw)).convert("RGBA")
    composited = composite_over_gray(rgba) if detect_needs_bg_replace(rgba) else rgba
    cropped = crop_to_content_ignore_solid_bg(composited, tolerance=15, expand_px=24)
    sharpened = enhance_after_crop(cropped, upscale=1.5, contrast=1.1, radius=1.2, percent=180, threshold=2)
    return sharpened.convert("RGB")


def _build_embedding_service() -> EmbeddingService:
    """Construct fg-clip-2's EmbeddingService directly. Settings come from the
    shared os.environ — `script/.env` was already loaded above."""
    fg_settings = FgclipSettings()
    logger.info(
        "loading_model | model_id=%s device_pref=%s dtype=%s",
        fg_settings.model_id, fg_settings.device_pref, fg_settings.torch_dtype,
    )
    return EmbeddingService(fg_settings)


def _process_batch(
    rows: list[dict],
    service: EmbeddingService,
    settings: Settings,
) -> tuple[list[dict], int]:
    """Returns (upsert_payload, fail_count)."""
    images: list[Image.Image] = []
    keep_rows: list[dict] = []
    fail = 0
    for row in rows:
        url = row["url"]
        raw = _download(url, settings)
        _polite_sleep(settings)
        if raw is None:
            fail += 1
            continue
        try:
            images.append(_preprocess_image(raw))
            keep_rows.append(row)
        except Exception as exc:  # noqa: BLE001
            logger.warning("preprocess_failed | id=%s exc=%s", row.get("clipart_id"), exc)
            fail += 1

    if not images:
        return [], fail

    vectors = service.embed_images(images=images, normalize=True)
    payload = []
    for row, vec in zip(keep_rows, vectors):
        payload.append({
            "clipart_id": int(row["clipart_id"]),
            "embedding": vec,
            "store": settings.store_name,
            "category": row.get("clipart_category_name", "") or "",
            "clipart_name": row.get("clipart_name", "") or "",
            "url": row.get("url", "") or "",
        })
    return payload, fail


def main() -> int:
    parser = argparse.ArgumentParser(description="Index cliparts into Milvus.")
    parser.add_argument("--csv", default=None, help="Path to product.csv (default from env).")
    parser.add_argument("--rebuild", action="store_true", help="Drop and recreate the collection.")
    parser.add_argument("--limit", type=int, default=None, help="Process at most N rows (smoke test).")
    parser.add_argument("--batch-size", type=int, default=None, help="Override BATCH_SIZE.")
    args = parser.parse_args()

    _setup_logging()
    settings = Settings()
    csv_path = Path(args.csv).resolve() if args.csv else settings.csv_abs_path
    batch_size = args.batch_size or settings.batch_size

    logger.info("config | csv=%s batch=%s rebuild=%s limit=%s", csv_path, batch_size, args.rebuild, args.limit)

    connect(settings)
    coll = ensure_collection(settings, rebuild=args.rebuild)

    rows = _read_csv(csv_path, args.limit)
    logger.info("loaded_csv | rows=%s", len(rows))

    if not args.rebuild:
        existing = query_existing_ids(coll)
        before = len(rows)
        rows = [r for r in rows if int(r["clipart_id"]) not in existing]
        logger.info("idempotent_skip | already=%s todo=%s", before - len(rows), len(rows))

    if not rows:
        logger.info("nothing_to_do")
        return 0

    service = _build_embedding_service()

    embedded = 0
    failed = 0
    for i in range(0, len(rows), batch_size):
        batch = rows[i : i + batch_size]
        payload, batch_fail = _process_batch(batch, service, settings)
        upserted = upsert_rows(coll, payload)
        embedded += upserted
        failed += batch_fail
        logger.info("batch_done | start=%s size=%s embedded=%s failed=%s", i, len(batch), upserted, batch_fail)

    coll.flush()
    logger.info("complete | embedded=%s failed=%s total_in_collection=%s", embedded, failed, coll.num_entities)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
