"""Search views: HTML index + filter_api + search_api."""
from __future__ import annotations

import json
import logging

from django.conf import settings
from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.http import require_GET

from . import milvus_client
from .embed_client import EmbedError, embed_text
from .kneedle import cut as kneedle_cut

logger = logging.getLogger(__name__)

STORE_NAME = "Sample User"
MAX_QUERY_LEN = 256


def search(request):
    return render(request, "search/index.html")


@require_GET
def filter_api(request):
    try:
        cats = milvus_client.list_categories(STORE_NAME)
    except Exception as exc:  # noqa: BLE001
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

    try:
        vec = embed_text(q)
    except EmbedError:
        return JsonResponse({"detail": "embedding_service_unavailable"}, status=503)

    parts = [f'store == "{STORE_NAME}"']
    if categories:
        parts.append(f"category in {json.dumps(categories, ensure_ascii=False)}")
    expr = " && ".join(parts)

    try:
        coll = milvus_client.get_collection()
        results = coll.search(
            data=[vec],
            anns_field="embedding",
            param={"metric_type": "IP", "params": {"ef": settings.SEARCH_EF}},
            limit=settings.SEARCH_TOP_K,
            expr=expr,
            output_fields=["clipart_id", "clipart_name", "url", "category"],
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("milvus_search_failed | expr=%s", expr)
        return JsonResponse({"detail": "milvus_unavailable"}, status=503)

    hits = list(results[0])
    scores = [float(h.distance) for h in hits]
    cut_at, elbow_score = kneedle_cut(scores)
    kept = hits[:cut_at]

    items = [
        {
            "id": int(h.entity.get("clipart_id")),
            "title": h.entity.get("clipart_name") or "",
            "image_url": h.entity.get("url") or "",
            "category": h.entity.get("category") or "",
            "store": STORE_NAME,
            "score": float(h.distance),
        }
        for h in kept
    ]
    return JsonResponse({
        "items": items,
        "total": len(hits),
        "cut_at": cut_at,
        "elbow_score": elbow_score,
    })
