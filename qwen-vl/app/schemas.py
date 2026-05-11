from __future__ import annotations

from pydantic import BaseModel, Field


class ScoreRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=512)
    image_urls: list[str] = Field(..., min_length=1, max_length=100)


class ScoreResponse(BaseModel):
    model_id: str
    device: str
    count: int
    scores: list[float]
    errors: list[str | None]
