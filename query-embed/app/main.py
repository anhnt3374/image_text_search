"""Tiny FastAPI service for embedding query strings.

Loads sentence-transformers/all-MiniLM-L6-v2 once at startup. CPU-only.
Returns L2-normalized 384-dim vectors so Milvus IP search equals cosine.
"""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

logger = logging.getLogger("query_embed")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

MODEL_ID = os.getenv("MODEL_ID", "sentence-transformers/all-MiniLM-L6-v2")


class EmbedRequest(BaseModel):
    text: str = Field(..., max_length=512)


class EmbedResponse(BaseModel):
    model_id: str
    dim: int
    vec: list[float]


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("loading model | model_id=%s", MODEL_ID)
    app.state.model = SentenceTransformer(MODEL_ID, device="cpu")
    app.state.dim = app.state.model.get_sentence_embedding_dimension()
    logger.info("model ready | dim=%d", app.state.dim)
    yield
    app.state.model = None


app = FastAPI(title="query-embed", lifespan=lifespan)


@app.post("/embed", response_model=EmbedResponse)
def embed(req: EmbedRequest) -> EmbedResponse:
    vec = app.state.model.encode(
        req.text,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    return EmbedResponse(model_id=MODEL_ID, dim=int(app.state.dim), vec=vec.tolist())
