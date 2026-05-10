"""Thin wrapper around pymilvus for the indexing script.

Owns: connect, ensure_collection (HNSW + INVERTED indexes), query existing
clipart_ids, batch upsert.
"""
from __future__ import annotations

import logging
from typing import Iterable

from pymilvus import (
    Collection,
    CollectionSchema,
    DataType,
    FieldSchema,
    connections,
    utility,
)

from settings import Settings

logger = logging.getLogger(__name__)

VECTOR_DIM = 768  # FG-CLIP2 base text/image projection size


def connect(settings: Settings) -> None:
    connections.connect(
        alias="default",
        host=settings.milvus_host,
        port=str(settings.milvus_port),
    )
    logger.info("milvus_connected | host=%s port=%s", settings.milvus_host, settings.milvus_port)


def _build_schema() -> CollectionSchema:
    return CollectionSchema(
        fields=[
            FieldSchema(name="clipart_id", dtype=DataType.INT64, is_primary=True, auto_id=False),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=VECTOR_DIM),
            FieldSchema(name="store", dtype=DataType.VARCHAR, max_length=64),
            FieldSchema(name="category", dtype=DataType.VARCHAR, max_length=256),
            FieldSchema(name="clipart_name", dtype=DataType.VARCHAR, max_length=512),
            FieldSchema(name="url", dtype=DataType.VARCHAR, max_length=1024),
        ],
        description="FG-CLIP2 clipart embeddings",
        enable_dynamic_field=False,
    )


def ensure_collection(settings: Settings, *, rebuild: bool) -> Collection:
    name = settings.milvus_collection
    if rebuild and utility.has_collection(name):
        logger.warning("dropping_collection | name=%s", name)
        utility.drop_collection(name)

    if utility.has_collection(name):
        coll = Collection(name)
        logger.info("collection_exists | name=%s rows=%s", name, coll.num_entities)
    else:
        coll = Collection(name=name, schema=_build_schema())
        logger.info("collection_created | name=%s", name)

    # Vector index — HNSW
    has_vec_index = any(idx.field_name == "embedding" for idx in coll.indexes)
    if not has_vec_index:
        coll.create_index(
            field_name="embedding",
            index_params={
                "index_type": "HNSW",
                "metric_type": "IP",
                "params": {"M": 16, "efConstruction": 200},
            },
        )
        logger.info("created_vector_index | type=HNSW")

    # Scalar indexes — inverted on store + category
    existing_idx_fields = {idx.field_name for idx in coll.indexes}
    for scalar in ("store", "category"):
        if scalar not in existing_idx_fields:
            coll.create_index(field_name=scalar, index_params={"index_type": "INVERTED"})
            logger.info("created_scalar_index | field=%s type=INVERTED", scalar)

    # Fail-fast assertion
    vec_idx = next(idx for idx in coll.indexes if idx.field_name == "embedding")
    assert vec_idx.params.get("index_type") == "HNSW", (
        f"embedding index expected HNSW, got {vec_idx.params}"
    )

    coll.load()
    return coll


def query_existing_ids(coll: Collection) -> set[int]:
    """Page through all clipart_ids already in the collection."""
    out: set[int] = set()
    batch = 16384
    offset = 0
    while True:
        rows = coll.query(
            expr="clipart_id >= 0",
            output_fields=["clipart_id"],
            offset=offset,
            limit=batch,
        )
        if not rows:
            break
        out.update(int(r["clipart_id"]) for r in rows)
        if len(rows) < batch:
            break
        offset += batch
    return out


def upsert_rows(
    coll: Collection,
    rows: Iterable[dict],
) -> int:
    """Upsert a batch. Each row dict needs all schema fields by name. Returns count."""
    rows = list(rows)
    if not rows:
        return 0
    # pymilvus upsert accepts a list of dicts when schema matches.
    coll.upsert(rows)
    return len(rows)
