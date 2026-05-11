"""Thin HTTP client for the qwen-vl /score endpoint."""
from __future__ import annotations

import logging

import httpx
from django.conf import settings

logger = logging.getLogger(__name__)


class QwenError(RuntimeError):
    """Raised when the qwen-vl service is unreachable or returns an error."""


def score_images(query: str, image_urls: list[str], timeout: float = 120.0) -> list[float]:
    """Return one [0,1] score per image URL. Caller handles fallback on error."""
    qwen_url = getattr(settings, "QWEN_URL", "http://localhost:8002")
    url = f"{qwen_url.rstrip('/')}/score"
    payload = {"query": query, "image_urls": image_urls}
    try:
        response = httpx.post(url, json=payload, timeout=timeout)
        response.raise_for_status()
    except httpx.HTTPError as exc:
        logger.warning("qwen_http_error | url=%s exc=%s", url, exc)
        raise QwenError(str(exc)) from exc

    body = response.json()
    scores = body.get("scores")
    if not isinstance(scores, list) or len(scores) != len(image_urls):
        raise QwenError(f"unexpected response shape: {body}")
    return [float(s) for s in scores]
