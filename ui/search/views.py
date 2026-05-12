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
from .florence_metadata import load_florence_metadata
from .florence_rerank import florence_rerank
from .kneedle import cut as kneedle_cut
from .qwen_client import QwenError, score_images as qwen_score_images
from .rerank import RERANK_METHODS, cluster_rerank, mmr_rerank

logger = logging.getLogger(__name__)

STORE_NAME = "Sample User"
MAX_QUERY_LEN = 256
TOP_K_HARD_MAX = 2000
RERANK_DEFAULT = "none"
CUTOFF_METHODS = ("none", "percent", "knee")
FIRST_PAGE_RERANK_METHODS = ("none", "qwen_fp8")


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


def _parse_cutoff(raw: str | None, default: str) -> str:
    if not raw:
        return default
    return raw if raw in CUTOFF_METHODS else default


def _parse_first_page_rerank(raw: str | None, default: str) -> str:
    if not raw:
        return default
    return raw if raw in FIRST_PAGE_RERANK_METHODS else default


def _parse_first_page_top(raw: str | None, choices: tuple[int, ...]) -> int:
    if not raw:
        return choices[0]
    try:
        v = int(raw)
    except (TypeError, ValueError):
        return choices[0]
    return v if v in choices else choices[0]


def _parse_pct(raw: str | None, default: float) -> float:
    if raw is None or raw == "":
        return default
    try:
        v = float(raw)
    except (TypeError, ValueError):
        return default
    if not (0.0 < v <= 1.0):
        return default
    return v


def _apply_cutoff(
    items: list[dict],
    scores: list[float],
    mode: str,
    pct: float,
) -> tuple[list[dict], int, float | None]:
    """Filter `items` by cutoff. Returns (kept_items, cut_at, elbow_score).

    Order from rerank is preserved (filter, not slice).
        none    -> keep all
        percent -> keep items with score >= pct * top_score
        knee    -> kneedle on score-desc list; keep items at-or-above the elbow
    """
    n = len(items)
    if n == 0 or mode == "none":
        return items, n, None

    if mode == "percent":
        top = max(scores)
        thresh = float(top * pct)
        kept = [it for it, s in zip(items, scores) if s >= thresh]
        return kept, len(kept), thresh

    if mode == "knee":
        sorted_scores = sorted(scores, reverse=True)
        cut_at_sorted, elbow = kneedle_cut(sorted_scores)
        if elbow is None or cut_at_sorted >= n or cut_at_sorted <= 0:
            return items, n, elbow
        threshold = sorted_scores[cut_at_sorted - 1]
        kept = [it for it, s in zip(items, scores) if s >= threshold]
        return kept, len(kept), float(elbow)

    return items, n, None


def search(request):
    return render(request, "search/index.html", {
        "enable_final_rerank": settings.ENABLE_FINAL_RERANK,
    })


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
    cutoff = _parse_cutoff(request.GET.get("cutoff"), settings.CUTOFF_DEFAULT)
    cutoff_pct = _parse_pct(request.GET.get("cutoff_pct"), settings.CUTOFF_PCT_DEFAULT)
    first_page_rerank = _parse_first_page_rerank(
        request.GET.get("first_page_rerank"),
        settings.FIRST_PAGE_RERANK_DEFAULT,
    )
    first_page_top = _parse_first_page_top(
        request.GET.get("first_page_top"),
        settings.FIRST_PAGE_RERANK_TOP_CHOICES,
    )
    if not settings.ENABLE_FINAL_RERANK:
        first_page_rerank = "none"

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

    if rerank == "florence":
        florence_meta = load_florence_metadata()
        if not florence_meta:
            logger.warning("rerank_florence_metadata_empty | falling back to none")
            rerank = "none"

    if rerank == "cluster":
        items, _ = cluster_rerank(
            raw_items, vectors, raw_scores,
            threshold=settings.CLUSTER_COSINE_THRESHOLD,
        )
    elif rerank == "mmr":
        items, _ = mmr_rerank(raw_items, vectors, raw_scores, lam=mmr_lambda)
    elif rerank == "florence":
        items, new_scores = florence_rerank(raw_items, raw_scores, q, florence_meta)
        for it, s in zip(items, new_scores):
            it["score"] = s
    else:
        items = raw_items

    final_scores = [it["score"] for it in items]
    items, cut_at, elbow_score = _apply_cutoff(items, final_scores, cutoff, cutoff_pct)

    first_page_applied = False
    if first_page_rerank == "qwen_fp8" and items:
        head = items[:first_page_top]
        tail = items[first_page_top:]
        try:
            scores = qwen_score_images(q, [it["image_url"] for it in head])
        except QwenError as exc:
            logger.warning("first_page_rerank_failed | falling back to none | exc=%s", exc)
        else:
            for it, s in zip(head, scores):
                it["score"] = float(s)
            head.sort(key=lambda it: it["score"], reverse=True)
            items = head + tail
            first_page_applied = True

    return JsonResponse({
        "items": items,
        "total": total,
        "cut_at": cut_at,
        "elbow_score": elbow_score,
        "rerank": rerank,
        "cutoff": cutoff,
        "cutoff_pct": cutoff_pct,
        "first_page_rerank": first_page_rerank if first_page_applied else "none",
        "first_page_top": first_page_top if first_page_applied else 0,
    })
