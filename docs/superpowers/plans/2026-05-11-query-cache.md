# Query Cache (Redis + Milvus semantic) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a two-layer query cache (Redis for exact match, Milvus for semantic similarity) in front of `search_api` so repeated/near-identical queries skip the embed + ANN round-trip.

**Architecture:** Two new Docker services (`redis`, `query-embed` running sentence-transformers `all-MiniLM-L6-v2`); one new Milvus collection `query_cache`; four new Django modules (`query_embed_client`, `redis_cache`, `semantic_cache`, `cache`); cheat-menu controls for cache mode and sim threshold. Cache is best-effort: any failure falls back silently to the full search path.

**Tech Stack:** Python 3.12, FastAPI, Django 6, sentence-transformers, redis-py 5, pymilvus 2.6, Docker Compose.

Reference spec: `docs/superpowers/specs/2026-05-11-query-cache-design.md`.

---

## File Structure

**Create:**
- `query-embed/Dockerfile`
- `query-embed/.dockerignore`
- `query-embed/requirements.txt`
- `query-embed/app/__init__.py`
- `query-embed/app/main.py`
- `ui/search/cache_keys.py` — pure functions: `normalize_query`, `canonical_filter`, `build_filter_key`, `build_redis_key`.
- `ui/search/query_embed_client.py` — HTTP client for `tib-query-embed`.
- `ui/search/redis_cache.py` — Redis get/set wrapper.
- `ui/search/semantic_cache.py` — Milvus query_cache init/search/insert.
- `ui/search/cache.py` — orchestrator + `LookupResult` dataclass.
- `ui/search/tests_cache.py` — unit + integration tests for cache layer.

**Modify:**
- `ui/requirements.txt` — add `redis>=5`.
- `ui/tib/settings.py` — add six env vars at the bottom.
- `ui/search/apps.py` — call `semantic_cache.init()` after `milvus_client.init()`.
- `ui/search/views.py` — parse new params, gate cache lookup + store around main search.
- `ui/search/templates/search/index.html` — two new cheat controls + status-bar suffix.
- `docker-compose.yml` — add `redis` and `query-embed` services; wire env vars to `ui`.

---

## Task 1: Add Django dependencies and settings

**Files:**
- Modify: `ui/requirements.txt`
- Modify: `ui/tib/settings.py`

- [ ] **Step 1: Add redis to ui/requirements.txt**

Append one line:

```
redis>=5,<6
```

- [ ] **Step 2: Add cache settings to ui/tib/settings.py**

Append at the end of `ui/tib/settings.py` (after the existing env block):

```python
# --- Query cache ---------------------------------------------------------------
REDIS_URL                  = _os.getenv("REDIS_URL", "redis://localhost:6379/0")
REDIS_CACHE_TTL_SEC        = int(_os.getenv("REDIS_CACHE_TTL_SEC", "86400"))
QUERY_EMBED_URL            = _os.getenv("QUERY_EMBED_URL", "http://localhost:8100")
QUERY_CACHE_COLLECTION     = _os.getenv("QUERY_CACHE_COLLECTION", "query_cache")
QUERY_CACHE_SIM_DEFAULT    = float(_os.getenv("QUERY_CACHE_SIM_DEFAULT", "0.98"))
CACHE_MODE_DEFAULT         = _os.getenv("CACHE_MODE_DEFAULT", "both")
```

- [ ] **Step 3: Install the new dep into ui venv (if running locally)**

Run: `cd ui && .venv/bin/pip install -r requirements.txt`
Expected: `redis` installed, no errors.

- [ ] **Step 4: Verify settings import cleanly**

Run: `cd ui && .venv/bin/python -c "from tib import settings; print(settings.REDIS_URL, settings.CACHE_MODE_DEFAULT)"`
Expected: `redis://localhost:6379/0 both`

- [ ] **Step 5: Commit**

```bash
cd /home/anhnt2112/Documents/simple_search_tib
git add ui/requirements.txt ui/tib/settings.py
git commit -m "ui: add redis dep + query-cache settings"
```

---

## Task 2: Cache key utilities (TDD)

**Files:**
- Create: `ui/search/cache_keys.py`
- Modify: `ui/search/tests_cache.py` (create)

- [ ] **Step 1: Write the failing tests**

Create `ui/search/tests_cache.py`:

```python
"""Tests for the query-cache layer."""
from django.test import SimpleTestCase

from search.cache_keys import (
    build_filter_key,
    build_redis_key,
    canonical_filter,
    normalize_query,
)


class NormalizeQueryTests(SimpleTestCase):
    def test_lowercases_and_strips(self):
        self.assertEqual(normalize_query("  Best DAD  "), "best dad")

    def test_collapses_internal_whitespace(self):
        self.assertEqual(normalize_query("hello\t\n  world"), "hello world")

    def test_preserves_unicode(self):
        self.assertEqual(normalize_query("  Weiß  "), "weiß")


class CanonicalFilterTests(SimpleTestCase):
    def test_sorts_categories(self):
        a = canonical_filter("S", ["B", "A"], 100)
        b = canonical_filter("S", ["A", "B"], 100)
        self.assertEqual(a, b)

    def test_includes_top_k(self):
        a = canonical_filter("S", [], 100)
        b = canonical_filter("S", [], 200)
        self.assertNotEqual(a, b)

    def test_compact_separators(self):
        self.assertNotIn(" ", canonical_filter("S", ["A"], 100))


class FilterKeyTests(SimpleTestCase):
    def test_stable_16_hex(self):
        k = build_filter_key("S", ["A", "B"], 100)
        self.assertEqual(len(k), 16)
        self.assertTrue(all(c in "0123456789abcdef" for c in k))

    def test_same_inputs_same_key(self):
        k1 = build_filter_key("S", ["A", "B"], 100)
        k2 = build_filter_key("S", ["B", "A"], 100)
        self.assertEqual(k1, k2)


class RedisKeyTests(SimpleTestCase):
    def test_format(self):
        rk = build_redis_key("filterhash16hexx", "best dad")
        self.assertTrue(rk.startswith("qc:filterhash16hexx:"))
        suffix = rk.split(":")[-1]
        self.assertEqual(len(suffix), 16)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd ui && .venv/bin/python manage.py test search.tests_cache -v 2`
Expected: ModuleNotFoundError (`search.cache_keys` doesn't exist yet).

- [ ] **Step 3: Implement cache_keys.py**

Create `ui/search/cache_keys.py`:

```python
"""Pure helpers for building cache keys.

Query strings are normalized (case/whitespace) before hashing. Filters are
serialized in a canonical JSON form so that `categories=[A,B]` and `[B,A]`
hash to the same `filter_key`. Hash truncation is sha256[:16] (64 bit),
which is comfortably collision-free at our scale (cache size << 2^32).
"""
from __future__ import annotations

import hashlib
import json


def normalize_query(q: str) -> str:
    return " ".join(q.lower().strip().split())


def canonical_filter(store: str, categories: list[str], top_k: int) -> str:
    return json.dumps(
        {"store": store, "categories": sorted(categories), "top_k": top_k},
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _short_hash(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def build_filter_key(store: str, categories: list[str], top_k: int) -> str:
    return _short_hash(canonical_filter(store, categories, top_k))


def build_redis_key(filter_key: str, q_norm: str) -> str:
    return f"qc:{filter_key}:{_short_hash(q_norm)}"
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd ui && .venv/bin/python manage.py test search.tests_cache -v 2`
Expected: 9 tests pass.

- [ ] **Step 5: Commit**

```bash
cd /home/anhnt2112/Documents/simple_search_tib
git add ui/search/cache_keys.py ui/search/tests_cache.py
git commit -m "ui: cache_keys — normalize query + canonical filter key"
```

---

## Task 3: query-embed service scaffold

**Files:**
- Create: `query-embed/Dockerfile`
- Create: `query-embed/.dockerignore`
- Create: `query-embed/requirements.txt`
- Create: `query-embed/app/__init__.py`
- Create: `query-embed/app/main.py`

- [ ] **Step 1: Create requirements**

Create `query-embed/requirements.txt`:

```
fastapi==0.136.1
uvicorn[standard]==0.46.0
sentence-transformers>=3,<4
torch==2.4.1
```

- [ ] **Step 2: Create FastAPI app**

Create `query-embed/app/__init__.py` (empty file).

Create `query-embed/app/main.py`:

```python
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
```

- [ ] **Step 3: Create Dockerfile**

Create `query-embed/Dockerfile`:

```dockerfile
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/root/.cache/huggingface

WORKDIR /app

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY app/ ./app/

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

Create `query-embed/.dockerignore`:

```
__pycache__/
*.pyc
.venv/
.pytest_cache/
```

- [ ] **Step 4: Commit (build will happen via docker compose in task 10)**

```bash
cd /home/anhnt2112/Documents/simple_search_tib
git add query-embed/
git commit -m "query-embed: new sentence-transformer service for query cache"
```

---

## Task 4: query_embed_client (HTTP client + TDD)

**Files:**
- Create: `ui/search/query_embed_client.py`
- Modify: `ui/search/tests_cache.py`

- [ ] **Step 1: Append failing tests**

Append to `ui/search/tests_cache.py`:

```python
from unittest.mock import patch, MagicMock

import httpx

from search.query_embed_client import QueryEmbedError, embed_query


class EmbedQueryTests(SimpleTestCase):
    def test_returns_vec_on_200(self):
        fake = MagicMock()
        fake.status_code = 200
        fake.json.return_value = {"model_id": "x", "dim": 3, "vec": [0.1, 0.2, 0.3]}
        fake.raise_for_status.return_value = None
        with patch("search.query_embed_client.httpx.post", return_value=fake) as p:
            vec = embed_query("best dad")
        self.assertEqual(vec, [0.1, 0.2, 0.3])
        args, kwargs = p.call_args
        self.assertEqual(kwargs["json"]["text"], "best dad")

    def test_raises_on_http_error(self):
        with patch(
            "search.query_embed_client.httpx.post",
            side_effect=httpx.ConnectError("refused"),
        ):
            with self.assertRaises(QueryEmbedError):
                embed_query("x")
```

- [ ] **Step 2: Run to verify failure**

Run: `cd ui && .venv/bin/python manage.py test search.tests_cache.EmbedQueryTests -v 2`
Expected: ImportError (`search.query_embed_client` missing).

- [ ] **Step 3: Implement query_embed_client**

Create `ui/search/query_embed_client.py`:

```python
"""HTTP client for the query-embed service (sentence-transformer)."""
from __future__ import annotations

import logging

import httpx
from django.conf import settings

logger = logging.getLogger(__name__)


class QueryEmbedError(RuntimeError):
    pass


def embed_query(text: str) -> list[float]:
    url = f"{settings.QUERY_EMBED_URL.rstrip('/')}/embed"
    try:
        resp = httpx.post(url, json={"text": text}, timeout=5.0)
        resp.raise_for_status()
    except httpx.HTTPError as exc:
        logger.warning("query_embed_http_error | url=%s exc=%s", url, exc)
        raise QueryEmbedError(str(exc)) from exc

    body = resp.json()
    vec = body.get("vec")
    if not vec:
        raise QueryEmbedError(f"no vec in response: {body}")
    return vec
```

- [ ] **Step 4: Run tests to verify pass**

Run: `cd ui && .venv/bin/python manage.py test search.tests_cache.EmbedQueryTests -v 2`
Expected: 2 tests pass.

- [ ] **Step 5: Commit**

```bash
cd /home/anhnt2112/Documents/simple_search_tib
git add ui/search/query_embed_client.py ui/search/tests_cache.py
git commit -m "ui: query_embed_client — HTTP client for tib-query-embed"
```

---

## Task 5: redis_cache (TDD)

**Files:**
- Create: `ui/search/redis_cache.py`
- Modify: `ui/search/tests_cache.py`

- [ ] **Step 1: Append failing tests**

Append to `ui/search/tests_cache.py`:

```python
from search.redis_cache import RedisCacheClient


class RedisCacheClientTests(SimpleTestCase):
    def _client(self, mock_redis):
        c = RedisCacheClient.__new__(RedisCacheClient)
        c._r = mock_redis
        c._ttl = 60
        return c

    def test_get_returns_decoded_json(self):
        mock = MagicMock()
        mock.get.return_value = b'{"items":[{"id":1}],"total":1}'
        c = self._client(mock)
        self.assertEqual(c.get("k"), {"items": [{"id": 1}], "total": 1})
        mock.get.assert_called_once_with("k")

    def test_get_returns_none_on_miss(self):
        mock = MagicMock()
        mock.get.return_value = None
        self.assertIsNone(self._client(mock).get("k"))

    def test_get_returns_none_on_redis_error(self):
        mock = MagicMock()
        mock.get.side_effect = ConnectionError("down")
        self.assertIsNone(self._client(mock).get("k"))

    def test_set_writes_with_ttl(self):
        mock = MagicMock()
        c = self._client(mock)
        c.set("k", {"items": []})
        args, kwargs = mock.setex.call_args
        self.assertEqual(args[0], "k")
        self.assertEqual(args[1], 60)
        # value is json-encoded
        import json
        self.assertEqual(json.loads(args[2]), {"items": []})

    def test_set_swallows_errors(self):
        mock = MagicMock()
        mock.setex.side_effect = ConnectionError("down")
        # should not raise
        self._client(mock).set("k", {"a": 1})
```

- [ ] **Step 2: Run to verify failure**

Run: `cd ui && .venv/bin/python manage.py test search.tests_cache.RedisCacheClientTests -v 2`
Expected: ImportError.

- [ ] **Step 3: Implement redis_cache**

Create `ui/search/redis_cache.py`:

```python
"""Thin wrapper around redis-py for the exact-match cache layer.

Every method swallows backend errors and returns None / no-ops, because the
cache must never break the main search request.
"""
from __future__ import annotations

import json
import logging

import redis
from django.conf import settings

logger = logging.getLogger(__name__)


class RedisCacheClient:
    def __init__(self) -> None:
        self._r = redis.Redis.from_url(settings.REDIS_URL, socket_timeout=2.0)
        self._ttl = settings.REDIS_CACHE_TTL_SEC

    def get(self, key: str) -> dict | None:
        try:
            raw = self._r.get(key)
        except Exception as exc:  # noqa: BLE001
            logger.warning("cache_redis_get_error | key=%s exc=%s", key, exc)
            return None
        if raw is None:
            return None
        try:
            return json.loads(raw)
        except (TypeError, ValueError) as exc:
            logger.warning("cache_redis_decode_error | key=%s exc=%s", key, exc)
            return None

    def set(self, key: str, value: dict) -> None:
        try:
            self._r.setex(key, self._ttl, json.dumps(value, ensure_ascii=False))
        except Exception as exc:  # noqa: BLE001
            logger.warning("cache_redis_set_error | key=%s exc=%s", key, exc)


_client: RedisCacheClient | None = None


def get_client() -> RedisCacheClient:
    global _client
    if _client is None:
        _client = RedisCacheClient()
    return _client
```

- [ ] **Step 4: Run tests**

Run: `cd ui && .venv/bin/python manage.py test search.tests_cache.RedisCacheClientTests -v 2`
Expected: 5 tests pass.

- [ ] **Step 5: Commit**

```bash
cd /home/anhnt2112/Documents/simple_search_tib
git add ui/search/redis_cache.py ui/search/tests_cache.py
git commit -m "ui: redis_cache — exact-match cache layer with silent failure"
```

---

## Task 6: semantic_cache (Milvus query_cache, TDD)

**Files:**
- Create: `ui/search/semantic_cache.py`
- Modify: `ui/search/tests_cache.py`

- [ ] **Step 1: Append failing tests**

Append to `ui/search/tests_cache.py`:

```python
from search.semantic_cache import SemanticCacheClient


class SemanticCacheClientTests(SimpleTestCase):
    def _client(self, mock_coll):
        c = SemanticCacheClient.__new__(SemanticCacheClient)
        c._coll = mock_coll
        return c

    def test_search_hit_above_threshold(self):
        hit = MagicMock()
        hit.distance = 0.99
        hit.entity.get.side_effect = lambda f: {
            "query_text": "best dad", "payload": '{"items":[{"id":1}],"total":1}'
        }[f]
        mock_coll = MagicMock()
        mock_coll.search.return_value = [[hit]]
        out = self._client(mock_coll).search([0.0] * 384, "fk", 0.95)
        self.assertEqual(out, {"items": [{"id": 1}], "total": 1})

    def test_search_miss_below_threshold(self):
        hit = MagicMock()
        hit.distance = 0.80
        mock_coll = MagicMock()
        mock_coll.search.return_value = [[hit]]
        self.assertIsNone(self._client(mock_coll).search([0.0] * 384, "fk", 0.95))

    def test_search_returns_none_on_milvus_error(self):
        mock_coll = MagicMock()
        mock_coll.search.side_effect = RuntimeError("down")
        self.assertIsNone(self._client(mock_coll).search([0.0] * 384, "fk", 0.95))

    def test_insert_calls_collection(self):
        mock_coll = MagicMock()
        self._client(mock_coll).insert(
            "q", [0.0] * 384, "fk", 100, {"items": [], "total": 0}
        )
        args, kwargs = mock_coll.insert.call_args
        row = args[0][0]  # pymilvus insert expects list of dicts
        self.assertEqual(row["query_text"], "q")
        self.assertEqual(row["filter_key"], "fk")
        self.assertEqual(row["top_k"], 100)

    def test_insert_skips_oversized_payload(self):
        mock_coll = MagicMock()
        big = {"items": [{"id": i, "x": "a" * 80} for i in range(2000)]}
        self._client(mock_coll).insert("q", [0.0] * 384, "fk", 2000, big)
        mock_coll.insert.assert_not_called()
```

- [ ] **Step 2: Run to verify failure**

Run: `cd ui && .venv/bin/python manage.py test search.tests_cache.SemanticCacheClientTests -v 2`
Expected: ImportError.

- [ ] **Step 3: Implement semantic_cache**

Create `ui/search/semantic_cache.py`:

```python
"""Milvus-backed semantic cache for past queries.

A second collection (`query_cache`) holds (query_vec, filter_key, payload)
rows. ANN search top-1 with `filter_key == X` returns the best historical
query for the *same filter*; if its cosine distance >= sim_threshold we
treat that as a cache hit and reuse its payload.
"""
from __future__ import annotations

import json
import logging
import time

from django.conf import settings
from pymilvus import Collection, CollectionSchema, DataType, FieldSchema, utility

logger = logging.getLogger(__name__)

_DIM = 384
_PAYLOAD_MAX = 65535


class SemanticCacheClient:
    def __init__(self) -> None:
        self._coll = _get_or_create_collection()

    def search(self, vec: list[float], filter_key: str, threshold: float) -> dict | None:
        try:
            results = self._coll.search(
                data=[vec],
                anns_field="query_vec",
                param={"metric_type": "IP", "params": {"ef": 32}},
                limit=1,
                expr=f'filter_key == "{filter_key}"',
                output_fields=["query_text", "payload"],
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("cache_milvus_search_error | exc=%s", exc)
            return None

        hits = list(results[0]) if results else []
        if not hits:
            return None
        top = hits[0]
        if float(top.distance) < threshold:
            return None
        try:
            return json.loads(top.entity.get("payload"))
        except (TypeError, ValueError) as exc:
            logger.warning("cache_milvus_decode_error | exc=%s", exc)
            return None

    def insert(
        self,
        query_text: str,
        vec: list[float],
        filter_key: str,
        top_k: int,
        payload: dict,
    ) -> None:
        try:
            payload_json = json.dumps(payload, ensure_ascii=False)
        except (TypeError, ValueError) as exc:
            logger.warning("cache_milvus_payload_encode_error | exc=%s", exc)
            return
        if len(payload_json.encode("utf-8")) > _PAYLOAD_MAX:
            logger.warning(
                "cache_payload_too_large | bytes=%d top_k=%d",
                len(payload_json), top_k,
            )
            return
        row = {
            "query_text": query_text[:256],
            "query_vec": vec,
            "filter_key": filter_key,
            "top_k": int(top_k),
            "payload": payload_json,
            "created_at": int(time.time()),
        }
        try:
            self._coll.insert([row])
        except Exception as exc:  # noqa: BLE001
            logger.warning("cache_milvus_insert_error | exc=%s", exc)


def _get_or_create_collection() -> Collection:
    name = settings.QUERY_CACHE_COLLECTION
    if utility.has_collection(name):
        coll = Collection(name)
        coll.load()
        return coll

    fields = [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
        FieldSchema(name="query_text", dtype=DataType.VARCHAR, max_length=256),
        FieldSchema(name="query_vec", dtype=DataType.FLOAT_VECTOR, dim=_DIM),
        FieldSchema(name="filter_key", dtype=DataType.VARCHAR, max_length=16),
        FieldSchema(name="top_k", dtype=DataType.INT64),
        FieldSchema(name="payload", dtype=DataType.VARCHAR, max_length=_PAYLOAD_MAX),
        FieldSchema(name="created_at", dtype=DataType.INT64),
    ]
    schema = CollectionSchema(fields, description="cached past queries")
    coll = Collection(name, schema=schema)
    coll.create_index(
        "query_vec",
        {"index_type": "HNSW", "metric_type": "IP", "params": {"M": 16, "efConstruction": 200}},
    )
    coll.create_index("filter_key", {"index_type": "Trie"})
    coll.load()
    logger.info("query_cache_collection_created | name=%s dim=%d", name, _DIM)
    return coll


_client: SemanticCacheClient | None = None


def get_client() -> SemanticCacheClient:
    global _client
    if _client is None:
        _client = SemanticCacheClient()
    return _client


def init() -> None:
    """Eagerly create the collection so first request doesn't pay setup cost."""
    get_client()
```

- [ ] **Step 4: Run tests**

Run: `cd ui && .venv/bin/python manage.py test search.tests_cache.SemanticCacheClientTests -v 2`
Expected: 5 tests pass.

- [ ] **Step 5: Commit**

```bash
cd /home/anhnt2112/Documents/simple_search_tib
git add ui/search/semantic_cache.py ui/search/tests_cache.py
git commit -m "ui: semantic_cache — milvus query_cache collection + search/insert"
```

---

## Task 7: cache orchestrator (TDD)

**Files:**
- Create: `ui/search/cache.py`
- Modify: `ui/search/tests_cache.py`

- [ ] **Step 1: Append failing tests**

Append to `ui/search/tests_cache.py`:

```python
from search.cache import CACHE_MODES, LookupResult, lookup, store


class CacheOrchestratorTests(SimpleTestCase):
    def setUp(self):
        self.patches = [
            patch("search.cache.redis_cache.get_client"),
            patch("search.cache.semantic_cache.get_client"),
            patch("search.cache.embed_query"),
        ]
        self.mock_redis = self.patches[0].start().return_value
        self.mock_milvus = self.patches[1].start().return_value
        self.mock_embed = self.patches[2].start()

    def tearDown(self):
        for p in self.patches:
            p.stop()

    def test_modes_constant(self):
        self.assertEqual(CACHE_MODES, ("off", "exact", "semantic", "both"))

    def test_off_skips_all(self):
        r = lookup("q", "fk", "off", 0.98)
        self.assertIsNone(r.hit)
        self.assertIsNone(r.source)
        self.assertIsNone(r.vec)
        self.mock_redis.get.assert_not_called()
        self.mock_milvus.search.assert_not_called()
        self.mock_embed.assert_not_called()

    def test_exact_only_hits_redis(self):
        self.mock_redis.get.return_value = {"items": [{"id": 1}], "total": 1}
        r = lookup("q", "fk", "exact", 0.98)
        self.assertEqual(r.source, "redis")
        self.mock_milvus.search.assert_not_called()
        self.mock_embed.assert_not_called()

    def test_semantic_skips_redis(self):
        self.mock_embed.return_value = [0.0] * 384
        self.mock_milvus.search.return_value = {"items": [], "total": 0}
        r = lookup("q", "fk", "semantic", 0.98)
        self.assertEqual(r.source, "milvus")
        self.assertEqual(r.vec, [0.0] * 384)
        self.mock_redis.get.assert_not_called()

    def test_both_redis_first_then_milvus(self):
        self.mock_redis.get.return_value = None
        self.mock_embed.return_value = [0.1] * 384
        self.mock_milvus.search.return_value = {"items": [{"id": 2}], "total": 1}
        r = lookup("q", "fk", "both", 0.98)
        self.assertEqual(r.source, "milvus")

    def test_both_miss_carries_vec_for_store(self):
        self.mock_redis.get.return_value = None
        self.mock_embed.return_value = [0.5] * 384
        self.mock_milvus.search.return_value = None
        r = lookup("q", "fk", "both", 0.98)
        self.assertIsNone(r.hit)
        self.assertEqual(r.vec, [0.5] * 384)

    def test_lookup_swallows_embed_failure(self):
        from search.query_embed_client import QueryEmbedError
        self.mock_embed.side_effect = QueryEmbedError("down")
        r = lookup("q", "fk", "semantic", 0.98)
        self.assertIsNone(r.hit)
        self.assertIsNone(r.vec)

    def test_store_writes_both_layers(self):
        payload = {"items": [], "total": 0}
        store("q", "fk", "both", payload, vec=[0.0] * 384)
        self.mock_redis.set.assert_called_once()
        self.mock_milvus.insert.assert_called_once()

    def test_store_off_writes_nothing(self):
        store("q", "fk", "off", {"items": []}, vec=None)
        self.mock_redis.set.assert_not_called()
        self.mock_milvus.insert.assert_not_called()

    def test_store_embeds_when_vec_missing(self):
        self.mock_embed.return_value = [0.7] * 384
        store("q", "fk", "exact", {"items": [], "total": 0}, vec=None)
        # exact mode still writes to both layers (write policy = always both)
        self.mock_redis.set.assert_called_once()
        self.mock_milvus.insert.assert_called_once()
        self.mock_embed.assert_called_once()
```

- [ ] **Step 2: Run to verify failure**

Run: `cd ui && .venv/bin/python manage.py test search.tests_cache.CacheOrchestratorTests -v 2`
Expected: ImportError.

- [ ] **Step 3: Implement cache.py**

Create `ui/search/cache.py`:

```python
"""Cache orchestrator: routes lookup/store calls to redis + semantic layers.

`mode` controls which layers are *read*; `store` always writes to both
layers when mode != off, so future requests under any mode can benefit
from earlier results. Cache errors are swallowed — they never propagate.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass

from . import redis_cache, semantic_cache
from .cache_keys import build_redis_key
from .query_embed_client import QueryEmbedError, embed_query

logger = logging.getLogger(__name__)

CACHE_MODES = ("off", "exact", "semantic", "both")


@dataclass
class LookupResult:
    hit: dict | None
    source: str | None    # "redis" | "milvus" | None
    vec: list[float] | None


def _embed_safe(q_norm: str) -> list[float] | None:
    try:
        return embed_query(q_norm)
    except QueryEmbedError:
        return None


def lookup(q_norm: str, filter_key: str, mode: str, sim_threshold: float) -> LookupResult:
    if mode == "off":
        return LookupResult(None, None, None)

    if mode in ("exact", "both"):
        rk = build_redis_key(filter_key, q_norm)
        try:
            hit = redis_cache.get_client().get(rk)
        except Exception as exc:  # noqa: BLE001
            logger.warning("cache_redis_lookup_error | exc=%s", exc)
            hit = None
        if hit is not None:
            return LookupResult(hit, "redis", None)
        if mode == "exact":
            return LookupResult(None, None, None)

    # mode in ("semantic", "both") and (exact missed if both)
    vec = _embed_safe(q_norm)
    if vec is None:
        return LookupResult(None, None, None)
    try:
        hit = semantic_cache.get_client().search(vec, filter_key, sim_threshold)
    except Exception as exc:  # noqa: BLE001
        logger.warning("cache_milvus_lookup_error | exc=%s", exc)
        hit = None
    if hit is not None:
        return LookupResult(hit, "milvus", vec)
    return LookupResult(None, None, vec)


def store(
    q_norm: str,
    filter_key: str,
    mode: str,
    payload: dict,
    vec: list[float] | None,
) -> None:
    if mode == "off":
        return

    # Redis write
    try:
        rk = build_redis_key(filter_key, q_norm)
        redis_cache.get_client().set(rk, payload)
    except Exception as exc:  # noqa: BLE001
        logger.warning("cache_redis_store_error | exc=%s", exc)

    # Milvus write — needs the vector. Embed if lookup didn't provide one.
    if vec is None:
        vec = _embed_safe(q_norm)
    if vec is None:
        return
    try:
        top_k = int(payload.get("filter", {}).get("top_k") or len(payload.get("items", [])))
        semantic_cache.get_client().insert(q_norm, vec, filter_key, top_k, payload)
    except Exception as exc:  # noqa: BLE001
        logger.warning("cache_milvus_store_error | exc=%s", exc)


def get_default_mode() -> str:
    from django.conf import settings
    m = getattr(settings, "CACHE_MODE_DEFAULT", "both")
    return m if m in CACHE_MODES else "both"


def get_default_sim() -> float:
    from django.conf import settings
    return float(getattr(settings, "QUERY_CACHE_SIM_DEFAULT", 0.98))


def parse_mode(raw: str | None) -> str:
    if raw and raw in CACHE_MODES:
        return raw
    return get_default_mode()


def parse_sim(raw: str | None) -> float:
    if raw is None or raw == "":
        return get_default_sim()
    try:
        v = float(raw)
    except (TypeError, ValueError):
        return get_default_sim()
    if not (0.90 <= v <= 1.00):
        return get_default_sim()
    return v


def now_ts() -> int:
    return int(time.time())
```

- [ ] **Step 4: Run tests**

Run: `cd ui && .venv/bin/python manage.py test search.tests_cache.CacheOrchestratorTests -v 2`
Expected: 10 tests pass.

- [ ] **Step 5: Commit**

```bash
cd /home/anhnt2112/Documents/simple_search_tib
git add ui/search/cache.py ui/search/tests_cache.py
git commit -m "ui: cache orchestrator — lookup/store with mode routing + vec reuse"
```

---

## Task 8: Wire semantic_cache.init() into app startup

**Files:**
- Modify: `ui/search/apps.py`

- [ ] **Step 1: Edit apps.py to add the init call**

Replace the contents of `ui/search/apps.py` with:

```python
import logging

from django.apps import AppConfig

logger = logging.getLogger(__name__)


class SearchConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "search"

    def ready(self) -> None:
        # init() is idempotent (guard at top) and pymilvus.connections.connect
        # is safe to call twice. Don't crash on connect failure — views will
        # surface 503 instead.
        try:
            from . import milvus_client
            milvus_client.init()
        except Exception as exc:  # noqa: BLE001
            logger.warning("milvus_init_skipped | exc=%s", exc)

        try:
            from . import semantic_cache
            semantic_cache.init()
        except Exception as exc:  # noqa: BLE001
            logger.warning("semantic_cache_init_skipped | exc=%s", exc)
```

- [ ] **Step 2: Verify Django still boots**

Run: `cd ui && .venv/bin/python manage.py check`
Expected: `System check identified no issues`.

- [ ] **Step 3: Commit**

```bash
cd /home/anhnt2112/Documents/simple_search_tib
git add ui/search/apps.py
git commit -m "ui: init semantic cache collection at app startup"
```

---

## Task 9: Integrate cache into search_api (TDD)

**Files:**
- Modify: `ui/search/views.py`
- Modify: `ui/search/tests_cache.py`

- [ ] **Step 1: Append failing integration tests**

Append to `ui/search/tests_cache.py`:

```python
from django.test import Client


class SearchApiCacheIntegrationTests(SimpleTestCase):
    def setUp(self):
        self.client = Client()
        self.patches = [
            patch("search.views.embed_text"),
            patch("search.views.milvus_client.get_collection"),
            patch("search.cache.redis_cache.get_client"),
            patch("search.cache.semantic_cache.get_client"),
            patch("search.cache.embed_query"),
        ]
        self.mock_embed_text = self.patches[0].start()
        self.mock_get_coll = self.patches[1].start()
        self.mock_redis = self.patches[2].start().return_value
        self.mock_milvus_cache = self.patches[3].start().return_value
        self.mock_embed_query = self.patches[4].start()

        # default: main search returns one hit
        h = MagicMock()
        h.distance = 0.9
        h.entity.get.side_effect = lambda f: {
            "clipart_id": 1, "clipart_name": "t", "url": "/x", "category": "c",
        }.get(f)
        self.mock_get_coll.return_value.search.return_value = [[h]]
        self.mock_embed_text.return_value = [0.0] * 768

        # cache layers default to miss
        self.mock_redis.get.return_value = None
        self.mock_milvus_cache.search.return_value = None
        self.mock_embed_query.return_value = [0.0] * 384

    def tearDown(self):
        for p in self.patches:
            p.stop()

    def test_redis_hit_short_circuits_main_search(self):
        self.mock_redis.get.return_value = {
            "items": [{"id": 9, "title": "cached", "image_url": "/c", "category": "c",
                       "store": "Sample User", "score": 0.95}],
            "total": 1,
        }
        resp = self.client.get("/api/search/", {"q": "x", "cache_mode": "exact"})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["cache"], "redis")
        self.assertEqual(body["items"][0]["id"], 9)
        self.mock_embed_text.assert_not_called()
        self.mock_get_coll.return_value.search.assert_not_called()

    def test_milvus_cache_hit(self):
        self.mock_redis.get.return_value = None
        self.mock_milvus_cache.search.return_value = {
            "items": [{"id": 8, "title": "sem", "image_url": "/s", "category": "c",
                       "store": "Sample User", "score": 0.99}],
            "total": 1,
        }
        resp = self.client.get(
            "/api/search/", {"q": "x", "cache_mode": "semantic", "sim_threshold": "0.95"},
        )
        self.assertEqual(resp.json()["cache"], "milvus")
        self.mock_embed_text.assert_not_called()

    def test_miss_writes_to_both_layers(self):
        resp = self.client.get("/api/search/", {"q": "x", "cache_mode": "both"})
        self.assertEqual(resp.status_code, 200)
        self.assertIsNone(resp.json()["cache"])
        self.mock_redis.set.assert_called_once()
        self.mock_milvus_cache.insert.assert_called_once()

    def test_off_bypasses_cache(self):
        resp = self.client.get("/api/search/", {"q": "x", "cache_mode": "off"})
        self.assertIsNone(resp.json()["cache"])
        self.mock_redis.get.assert_not_called()
        self.mock_redis.set.assert_not_called()
        self.mock_milvus_cache.search.assert_not_called()
        self.mock_milvus_cache.insert.assert_not_called()

    def test_rerank_mmr_bypasses_cache(self):
        # rerank cluster/mmr need embeddings → cache should be skipped both ways
        h = MagicMock()
        h.distance = 0.9
        h.entity.get.side_effect = lambda f: {
            "clipart_id": 1, "clipart_name": "t", "url": "/x", "category": "c",
            "embedding": [0.0] * 768,
        }.get(f)
        self.mock_get_coll.return_value.search.return_value = [[h]]
        resp = self.client.get("/api/search/", {"q": "x", "rerank": "mmr"})
        self.assertEqual(resp.status_code, 200)
        self.assertIsNone(resp.json()["cache"])
        self.mock_redis.get.assert_not_called()
        self.mock_redis.set.assert_not_called()
```

- [ ] **Step 2: Run to verify failure**

Run: `cd ui && .venv/bin/python manage.py test search.tests_cache.SearchApiCacheIntegrationTests -v 2`
Expected: failures (views.py not yet integrated).

- [ ] **Step 3: Modify views.py to integrate cache**

Replace the contents of `ui/search/views.py` with:

```python
"""Search views: HTML index + filter_api + search_api."""
from __future__ import annotations

import json
import logging
import time

import numpy as np
from django.conf import settings
from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.http import require_GET

from . import cache, milvus_client
from .cache_keys import build_filter_key, normalize_query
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

    cache_mode = cache.parse_mode(request.GET.get("cache_mode"))
    sim_threshold = cache.parse_sim(request.GET.get("sim_threshold"))

    top_k = _parse_top(request.GET.get("top"), settings.SEARCH_TOP_K)
    ef = max(settings.SEARCH_EF, top_k)

    q_norm = normalize_query(q)
    filter_key = build_filter_key(STORE_NAME, categories, top_k)

    # ---- Cache lookup (only for rerank=none) ---------------------------------
    cache_engaged = cache_mode != "off" and rerank == "none"
    lookup_result = cache.LookupResult(None, None, None)
    if cache_engaged:
        lookup_result = cache.lookup(q_norm, filter_key, cache_mode, sim_threshold)
        if lookup_result.hit is not None:
            cached_items = lookup_result.hit.get("items", [])
            cached_scores = [it["score"] for it in cached_items]
            cut_at, elbow_score = kneedle_cut(cached_scores)
            return JsonResponse({
                "items": cached_items[:cut_at],
                "total": lookup_result.hit.get("total", len(cached_items)),
                "cut_at": cut_at,
                "elbow_score": elbow_score,
                "rerank": "none",
                "cache": lookup_result.source,
            })

    # ---- Main search path (unchanged) ----------------------------------------
    try:
        vec = embed_text(q)
    except EmbedError:
        return JsonResponse({"detail": "embedding_service_unavailable"}, status=503)

    parts = [f'store == "{STORE_NAME}"']
    if categories:
        parts.append(f"category in {json.dumps(categories, ensure_ascii=False)}")
    expr = " && ".join(parts)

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

    # ---- Cache store (only for rerank=none) ----------------------------------
    if cache_engaged and rerank == "none":
        cache.store(
            q_norm,
            filter_key,
            cache_mode,
            payload={
                "query_text": q_norm,
                "filter": {"store": STORE_NAME, "categories": sorted(categories), "top_k": top_k},
                "items": raw_items,
                "total": total,
                "created_at": int(time.time()),
            },
            vec=lookup_result.vec,
        )

    return JsonResponse({
        "items": items,
        "total": total,
        "cut_at": cut_at,
        "elbow_score": elbow_score,
        "rerank": rerank,
        "cache": None,
    })
```

- [ ] **Step 4: Run all cache tests**

Run: `cd ui && .venv/bin/python manage.py test search.tests_cache -v 2`
Expected: all tests pass.

- [ ] **Step 5: Run the full Django test suite to check no regressions**

Run: `cd ui && .venv/bin/python manage.py test search -v 2`
Expected: all tests pass (existing + new).

- [ ] **Step 6: Commit**

```bash
cd /home/anhnt2112/Documents/simple_search_tib
git add ui/search/views.py ui/search/tests_cache.py
git commit -m "ui: search_api cache integration — lookup + store + cache field in response"
```

---

## Task 10: docker-compose — redis + query-embed services

**Files:**
- Modify: `docker-compose.yml`

- [ ] **Step 1: Add the two new services**

Insert before the `ui:` block in `docker-compose.yml`:

```yaml
  redis:
    image: redis:7-alpine
    container_name: tib-redis
    command: ["redis-server", "--save", "", "--appendonly", "no"]
    healthcheck:
      test: ["CMD", "redis-cli", "ping"]
      interval: 10s
      timeout: 5s
      retries: 3
    networks: [tib-net]

  query-embed:
    build:
      context: ./query-embed
    container_name: tib-query-embed
    healthcheck:
      test: ["CMD", "python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8000/docs', timeout=5)"]
      interval: 30s
      start_period: 60s
      timeout: 10s
      retries: 5
    networks: [tib-net]
```

- [ ] **Step 2: Wire new env vars into the ui service**

Inside the existing `ui:` service block, extend `environment:` with:

```yaml
      REDIS_URL: redis://redis:6379/0
      QUERY_EMBED_URL: http://query-embed:8000
```

And extend the existing `depends_on:` map with:

```yaml
      redis:
        condition: service_started
      query-embed:
        condition: service_healthy
```

- [ ] **Step 3: Sanity-check compose syntax**

Run: `cd /home/anhnt2112/Documents/simple_search_tib && docker compose config --quiet`
Expected: exits 0 with no output (syntax is valid).

- [ ] **Step 4: Build the new images (no `up` yet)**

Run: `cd /home/anhnt2112/Documents/simple_search_tib && docker compose build query-embed redis`
Expected: builds successfully (query-embed downloads sentence-transformer model into the image during first run — slow).

- [ ] **Step 5: Commit**

```bash
cd /home/anhnt2112/Documents/simple_search_tib
git add docker-compose.yml
git commit -m "compose: add redis + query-embed services for query cache"
```

---

## Task 11: Cheat-menu controls + status-bar `cache` field

**Files:**
- Modify: `ui/search/templates/search/index.html`

- [ ] **Step 1: Add cache controls to the cheat panel**

In `ui/search/templates/search/index.html`, locate the existing `.cheat-panel` block (around line 106). After the existing `field-row` for `mmr_lambda`, insert two new rows:

```html
      <div class="field-row">
        <label for="cacheMode">Cache mode</label>
        <select id="cacheMode">
          <option value="off">off</option>
          <option value="exact">exact</option>
          <option value="semantic">semantic</option>
          <option value="both" selected>both</option>
        </select>
      </div>
      <div class="field-row">
        <label for="simThreshold">Sim threshold <span id="simThresholdLabel">0.98</span></label>
        <input type="range" id="simThreshold" min="0.90" max="1.00" step="0.01" value="0.98">
      </div>
```

- [ ] **Step 2: Add JS to wire the controls**

Inside the existing inline `<script>` block (the one that already wires `$rerank` and `$mmrLambda`), add near the other `getElementById` declarations:

```javascript
    const $cacheMode = document.getElementById('cacheMode');
    const $simThreshold = document.getElementById('simThreshold');
    const $simThresholdLabel = document.getElementById('simThresholdLabel');
```

And add listeners + helper near the other `addEventListener` calls:

```javascript
    function updateSimThresholdState() {
      const mode = $cacheMode.value;
      const enabled = (mode === 'semantic' || mode === 'both');
      $simThreshold.disabled = !enabled;
    }
    $cacheMode.addEventListener('change', updateSimThresholdState);
    $simThreshold.addEventListener('input', () => {
      $simThresholdLabel.textContent = parseFloat($simThreshold.value).toFixed(2);
    });
    updateSimThresholdState();
```

- [ ] **Step 3: Append the two params in the URL builder**

Find the section that builds the search URL (around the line setting `u.searchParams.set('rerank', $rerank.value);`). After the `rerank` / `mmr_lambda` lines, add:

```javascript
      u.searchParams.set('cache_mode', $cacheMode.value);
      if ($cacheMode.value === 'semantic' || $cacheMode.value === 'both') {
        u.searchParams.set('sim_threshold', parseFloat($simThreshold.value).toFixed(2));
      }
```

- [ ] **Step 4: Show `cache` in the status bar**

Find the line that builds the status string (currently ends `... · rerank=${rerankLabel}`). Replace it with:

```javascript
      const cacheLabel = (body.cache || 'miss');
      const cacheSuffix = ($cacheMode.value === 'off') ? '' : ` · cache=${cacheLabel}`;
      $status.textContent = `${body.items.length} shown · cut@${body.cut_at}/${body.total} · elbow=${elbow} · top=${$topK.value} · rerank=${rerankLabel}${cacheSuffix}`;
```

- [ ] **Step 5: Manual UI smoke test**

Start the stack:

```bash
cd /home/anhnt2112/Documents/simple_search_tib
docker compose up -d
```

Open `http://localhost:8080` (or whatever `UI_HOST_PORT` resolves to). Verify:
- The cheat panel shows the new `Cache mode` and `Sim threshold` rows.
- Switching `Cache mode` to `off`/`exact` disables the threshold slider.
- A search shows `· cache=miss` first time, `· cache=redis` on identical re-search, and `· cache=milvus` for a near-identical paraphrase.

If anything is wrong, fix inline and re-test.

- [ ] **Step 6: Commit**

```bash
cd /home/anhnt2112/Documents/simple_search_tib
git add ui/search/templates/search/index.html
git commit -m "ui: cheat-menu cache mode + sim threshold + status-bar cache=… suffix"
```

---

## Task 12: End-to-end verification

**Files:** none (verification only)

- [ ] **Step 1: Full stack up**

Run:

```bash
cd /home/anhnt2112/Documents/simple_search_tib
docker compose up -d
docker compose ps
```

Expected: all six services (etcd, minio, milvus, fg-clip-2, redis, query-embed, ui) show `running` / `healthy`.

- [ ] **Step 2: Verify query-embed responds**

Run:

```bash
docker compose exec query-embed python -c "import urllib.request, json; \
  r = urllib.request.urlopen('http://localhost:8000/docs'); print(r.status)"
```

Expected: `200`.

Then test the endpoint from the ui container's perspective:

```bash
docker compose exec ui python -c "import httpx; print(httpx.post('http://query-embed:8000/embed', json={'text':'best dad'}).json()['dim'])"
```

Expected: `384`.

- [ ] **Step 3: Verify Redis reachable**

Run: `docker compose exec ui python -c "import redis; r=redis.Redis.from_url('redis://redis:6379/0'); print(r.ping())"`
Expected: `True`.

- [ ] **Step 4: Verify query_cache collection created**

Run:

```bash
docker compose exec ui python -c "
import django, os; os.environ.setdefault('DJANGO_SETTINGS_MODULE','tib.settings'); django.setup();
from pymilvus import utility, connections
from django.conf import settings
connections.connect(host=settings.MILVUS_HOST, port=str(settings.MILVUS_PORT))
print(utility.has_collection(settings.QUERY_CACHE_COLLECTION))
"
```

Expected: `True`.

- [ ] **Step 5: Functional check via curl**

Run two identical searches and observe `cache` field:

```bash
curl -s 'http://localhost:8080/api/search/?q=best+dad&cache_mode=both' | python -c "import sys,json;print(json.load(sys.stdin)['cache'])"
curl -s 'http://localhost:8080/api/search/?q=best+dad&cache_mode=both' | python -c "import sys,json;print(json.load(sys.stdin)['cache'])"
```

Expected: first prints `None` (miss + write); second prints `redis`.

Now test a paraphrase:

```bash
curl -s 'http://localhost:8080/api/search/?q=greatest+dad&cache_mode=semantic&sim_threshold=0.85' | python -c "import sys,json;print(json.load(sys.stdin)['cache'])"
```

Expected: `milvus` if MiniLM rates "best dad" ≈ "greatest dad" above 0.85 (which it should). If `None`, lower the threshold or pick a closer paraphrase.

- [ ] **Step 6: Confirm cache mode `off` bypasses cache**

Run:

```bash
curl -s 'http://localhost:8080/api/search/?q=best+dad&cache_mode=off' | python -c "import sys,json;print(json.load(sys.stdin)['cache'])"
```

Expected: `None`.

- [ ] **Step 7: Tail logs to confirm no `cache_*_error` warnings under normal use**

Run: `docker compose logs --tail=200 ui | grep -i cache || echo "no cache log lines"`
Expected: only info-level lines (or no output). Errors here indicate a config bug — fix before considering the feature done.

- [ ] **Step 8: Commit any tiny tweaks discovered during verification**

If you found and fixed issues during steps 5–7, commit them as `fix: …` commits.

---

## Self-review checklist (after writing this plan)

Run mentally:
- **Spec coverage**: every section of the spec maps to a task. Architecture → tasks 3, 5, 6, 10. Data flow → task 9. Cache keys → task 2. Settings → task 1. UI → task 11. Tests → integrated in each TDD task. ✓
- **No placeholders / TBDs** anywhere. ✓
- **Type consistency**: `LookupResult` defined in task 7 used unchanged in task 9 (`cache.LookupResult(None, None, None)`); `parse_mode` / `parse_sim` defined in task 7 used in task 9 (`cache.parse_mode(...)`); `build_filter_key` / `normalize_query` defined in task 2 used in task 9. ✓
- **Frequent commits**: 11 commits across 12 tasks. ✓
