# app/schemas.py
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class TextEmbeddingRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1)
    walk_type: Literal["short", "long"] = "short"
    normalize: bool = True


class EmbeddingResponse(BaseModel):
    model_id: str
    device: str
    dtype: str
    dimension: int
    count: int
    embeddings: list[list[float]]

