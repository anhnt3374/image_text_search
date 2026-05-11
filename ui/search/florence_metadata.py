"""Loader for Florence-2-extracted metadata (jsonl).

Reads `florence_metadata.jsonl` (one record per line, keyed by clipart_id)
produced by `notebook/florence_metadata.ipynb` and returns a normalized
mapping {clipart_id: {caption, regions, objects, ocr}} where the nested
Florence-2 dicts have been flattened to plain strings / lists of strings.

The parsed dict is cached and reloaded only when the file's mtime changes.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from django.conf import settings

logger = logging.getLogger(__name__)

_cache: dict = {"path": None, "mtime": None, "data": {}}


def _normalize_record(rec: dict) -> dict:
    out = {"caption": "", "regions": [], "objects": [], "ocr": ""}

    cap = rec.get("caption")
    if isinstance(cap, str):
        out["caption"] = cap

    regions = rec.get("regions")
    if isinstance(regions, dict):
        out["regions"] = [s for s in regions.get("labels", []) if isinstance(s, str)]

    objects = rec.get("objects")
    if isinstance(objects, dict):
        out["objects"] = [s for s in objects.get("labels", []) if isinstance(s, str)]

    ocr = rec.get("ocr")
    if isinstance(ocr, str):
        out["ocr"] = ocr
    elif isinstance(ocr, dict):
        out["ocr"] = " ".join(s for s in ocr.get("labels", []) if isinstance(s, str))

    return out


def load_florence_metadata() -> dict[int, dict]:
    """Return mapping clipart_id -> normalized metadata. Cached by mtime.

    Missing file → empty dict + warning (caller is expected to fall back).
    Lines with `"error"` keys (failed extractions) are skipped.
    """
    path = Path(settings.FLORENCE_METADATA_PATH)
    if not path.exists():
        logger.warning("florence_metadata_missing | path=%s", path)
        return {}

    mtime = path.stat().st_mtime
    if _cache["path"] == str(path) and _cache["mtime"] == mtime:
        return _cache["data"]

    data: dict[int, dict] = {}
    with path.open() as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                cid = int(rec["clipart_id"])
            except (json.JSONDecodeError, KeyError, ValueError, TypeError):
                logger.warning("florence_metadata_bad_line | line=%d", ln)
                continue
            if "error" in rec:
                continue
            data[cid] = _normalize_record(rec)

    _cache["path"] = str(path)
    _cache["mtime"] = mtime
    _cache["data"] = data
    logger.info("florence_metadata_loaded | path=%s entries=%d", path, len(data))
    return data
