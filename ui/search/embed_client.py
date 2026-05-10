"""Thin HTTP client for fg-clip-2's /embeddings/text endpoint."""
from __future__ import annotations

import logging

import httpx
from django.conf import settings

logger = logging.getLogger(__name__)


class EmbedError(RuntimeError):
    """Raised when the fg-clip-2 service is unreachable or returns an error."""


def embed_text(text: str, walk_type: str = "short") -> list[float]:
    fgclip_url = getattr(settings, "FGCLIP_URL", "http://localhost:8000")
    url = f"{fgclip_url.rstrip('/')}/embeddings/text"
    payload = {"texts": [text], "walk_type": walk_type, "normalize": True}
    try:
        response = httpx.post(url, json=payload, timeout=10.0)
        response.raise_for_status()
    except httpx.HTTPError as exc:
        logger.warning("embed_http_error | url=%s exc=%s", url, exc)
        raise EmbedError(str(exc)) from exc

    body = response.json()
    embeddings = body.get("embeddings")
    if not embeddings:
        raise EmbedError(f"no embeddings in response: {body}")
    return embeddings[0]
