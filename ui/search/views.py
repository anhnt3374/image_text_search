"""Search views: HTML index + filter_api + search_api."""
from __future__ import annotations

import json
import logging

import numpy as np
from django.conf import settings
from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.http import require_GET

from . import milvus_client
from .embed_client import EmbedError, embed_text
from .kneedle import cut as kneedle_cut
from .rerank import RERANK_METHODS, cluster_rerank, mmr_rerank

logger = logging.getLogger(__name__)

STORE_NAME = "Sample User"
MAX_QUERY_LEN = 256
TOP_K_HARD_MAX = 2000
RERANK_DEFAULT = "none"


def _parse_top(raw: str | None, default: int) -> int:
    if not raw:
        return default
    try:
        v = int(raw)
    except (TypeError, ValueError):
        return default
    return max(1, min(v, TOP_K_HARD_MAX))


def _parse_rerank(raw: str | None) -> str:
    if not raw:
        return RERANK_DEFAULT
    return raw if raw in RERANK_METHODS else RERANK_DEFAULT


def _parse_lambda(raw: str | None, default: float) -> float:
    if raw is None or raw == "":
        return default
    try:
        v = float(raw)
    except (TypeError, ValueError):
        return default
    if not (0.0 <= v <= 1.0):
        return default
    return v


def search(request):
    return render(request, "search/index.html")


@require_GET
def filter_api(request):
    try:
        cats = milvus_client.list_categories(STORE_NAME)
    except Exception:  # noqa: BLE001
        logger.exception("filter_api_failed")
        return JsonResponse({"detail": "milvus_unavailable"}, status=503)
    return JsonResponse({"stores": [STORE_NAME], "categories": cats})


@require_GET
def search_api(request):
    q = (request.GET.get("q") or "").strip()
    if not q:
        return JsonResponse({"detail": "q is required"}, status=400)
    if len(q) > MAX_QUERY_LEN:
        return JsonResponse({"detail": f"q too long (max {MAX_QUERY_LEN})"}, status=400)

    categories = request.GET.getlist("categories[]")
    rerank = _parse_rerank(request.GET.get("rerank"))
    mmr_lambda = _parse_lambda(request.GET.get("mmr_lambda"), settings.MMR_LAMBDA_DEFAULT)

    try:
        vec = embed_text(q)
    except EmbedError:
        return JsonResponse({"detail": "embedding_service_unavailable"}, status=503)

    parts = [f'store == "{STORE_NAME}"']
    if categories:
        parts.append(f"category in {json.dumps(categories, ensure_ascii=False)}")
    expr = " && ".join(parts)

    top_k = _parse_top(request.GET.get("top"), settings.SEARCH_TOP_K)
    ef = max(settings.SEARCH_EF, top_k)

    output_fields = ["clipart_id", "clipart_name", "url", "category"]
    if rerank in ("cluster", "mmr"):
        output_fields.append("embedding")

    try:
        coll = milvus_client.get_collection()
        results = coll.search(
            data=[vec],
            anns_field="embedding",
            param={"metric_type": "IP", "params": {"ef": ef}},
            limit=top_k,
            expr=expr,
            output_fields=output_fields,
        )
    except Exception:  # noqa: BLE001
        logger.exception("milvus_search_failed | expr=%s", expr)
        return JsonResponse({"detail": "milvus_unavailable"}, status=503)

    hits = list(results[0])
    total = len(hits)
    raw_scores = [float(h.distance) for h in hits]
    raw_items = [
        {
            "id": int(h.entity.get("clipart_id")),
            "title": h.entity.get("clipart_name") or "",
            "image_url": h.entity.get("url") or "",
            "category": h.entity.get("category") or "",
            "store": STORE_NAME,
            "score": float(h.distance),
        }
        for h in hits
    ]

    if rerank in ("cluster", "mmr"):
        embeddings = [h.entity.get("embedding") for h in hits]
        if any(not e for e in embeddings):
            logger.warning("rerank_embedding_missing | rerank=%s falling back to none", rerank)
            rerank = "none"
        else:
            vectors = np.array([list(e) for e in embeddings], dtype=np.float32)

    if rerank == "cluster":
        items, _ = cluster_rerank(
            raw_items, vectors, raw_scores,
            threshold=settings.CLUSTER_COSINE_THRESHOLD,
        )
        cut_at = len(items)
        elbow_score = None
    elif rerank == "mmr":
        items, _ = mmr_rerank(raw_items, vectors, raw_scores, lam=mmr_lambda)
        cut_at = len(items)
        elbow_score = None
    else:
        cut_at, elbow_score = kneedle_cut(raw_scores)
        items = raw_items[:cut_at]

    return JsonResponse({
        "items": items,
        "total": total,
        "cut_at": cut_at,
        "elbow_score": elbow_score,
        "rerank": rerank,
    })
