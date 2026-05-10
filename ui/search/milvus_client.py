"""Singleton-style Milvus access for the Django UI.

`init()` is called from SearchConfig.ready() once per process. `get_collection()`
returns the loaded Collection. `list_categories()` is cached (5 min TTL).
"""
from __future__ import annotations

import logging
import time

from django.conf import settings
from pymilvus import Collection, connections

logger = logging.getLogger(__name__)

_collection: Collection | None = None
_categories_cache: dict = {"data": None, "ts": 0.0}
_CATEGORIES_TTL_SEC = 300


def init() -> None:
    global _collection
    if _collection is not None:
        return
    connections.connect(
        alias="default",
        host=settings.MILVUS_HOST,
        port=str(settings.MILVUS_PORT),
    )
    _collection = Collection(settings.MILVUS_COLLECTION)
    _collection.load()
    logger.info(
        "milvus_init | host=%s port=%s collection=%s",
        settings.MILVUS_HOST, settings.MILVUS_PORT, settings.MILVUS_COLLECTION,
    )


def get_collection() -> Collection:
    if _collection is None:
        raise RuntimeError("milvus not initialized — SearchConfig.ready() must run first")
    return _collection


def list_categories(store: str = "Sample User") -> list[str]:
    now = time.time()
    if _categories_cache["data"] is not None and now - _categories_cache["ts"] < _CATEGORIES_TTL_SEC:
        return _categories_cache["data"]
    coll = get_collection()
    rows = coll.query(
        expr=f'store == "{store}"',
        output_fields=["category"],
        limit=16384,
    )
    cats = sorted({r["category"] for r in rows if r.get("category")})
    _categories_cache["data"] = cats
    _categories_cache["ts"] = now
    return cats
