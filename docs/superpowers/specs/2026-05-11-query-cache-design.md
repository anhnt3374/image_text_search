# Query cache (Redis + Milvus semantic) — design

**Date**: 2026-05-11
**Status**: approved
**Scope**: add a two-layer cache in front of the main Milvus search path. Layer 1 is exact-match (Redis), layer 2 is semantic-similarity (Milvus, second collection). Goal: skip the cost of `fg-clip-2 /embeddings/text` + main-collection ANN when a near-identical query was seen recently.

## Goals

- Skip the embed + ANN search round-trip when the (normalized query, filter, top_k) tuple is in cache.
- Skip those same calls when a semantically-near-identical query (cosine ≥ threshold) with the *same filter* is in cache.
- Two cache layers, independent: Redis (exact, fast, expires) and Milvus (semantic, persistent).
- User-selectable per-request via cheat menu: `off / exact / semantic / both`.
- Cache failures must never break the search request — silent fallback to the full path.

## Non-goals (v1)

- Caching for `rerank=cluster` / `rerank=mmr`. The cache only stores items+scores, not embeddings, so non-`none` rerank forces a cache miss. (Future v2: optionally fetch embeddings by ID from the main collection after a cache hit.)
- Admin/flush HTTP endpoints. Use `redis-cli FLUSHDB` and Milvus `drop_collection` directly during dev.
- Per-user / multi-tenant cache scoping. Single-user system.
- Hit-rate dashboard / cache stats endpoint.
- Background eviction job for the Milvus query_cache collection (no expire in v1).

## Architecture

### New services (docker-compose.yml)

1. **`tib-redis`** — image `redis:7-alpine`. Network `tib-net` only (no host port exposed). Optional volume for persistence; not required.
2. **`tib-query-embed`** — new folder `query-embed/` at repo root. FastAPI service that loads `sentence-transformers/all-MiniLM-L6-v2` (384-dim, CPU). Exposes `POST /embed` → `{"vec": [...]}`. CPU-only (model is small).

### New Milvus collection

- Name: `query_cache` (configurable via env `QUERY_CACHE_COLLECTION`).
- Same Milvus instance as `cliparts`. Created on UI startup via `SearchConfig.ready()` if missing.

### New Django code (ui/search/)

| file                     | purpose                                                                 |
|--------------------------|-------------------------------------------------------------------------|
| `query_embed_client.py`  | Thin HTTP client for `tib-query-embed /embed`. Raises `EmbedError` on failure (mirrors `embed_client.py`). |
| `redis_cache.py`         | Exact-match layer: `get(key)`, `set(key, value, ttl)`. Wraps `redis.Redis.from_url(REDIS_URL)`. |
| `semantic_cache.py`      | Milvus query_cache layer: `init()` (create collection + indexes if needed), `search(vec, filter_key, threshold)` → payload or None, `insert(query_text, vec, filter_key, top_k, payload)`. |
| `cache.py`               | Orchestrator: `lookup(q_norm, filter_key, mode, sim_threshold) -> LookupResult` and `store(q_norm, filter_key, mode, payload, vec)`. Catches all exceptions, logs, returns no-hit / no-op. `LookupResult` is a small dataclass `{hit: payload | None, source: "redis"|"milvus"|None, vec: list[float] | None}` — the orchestrator computes the query embedding lazily during semantic lookup and returns it so `store` can reuse it (avoid double embed). |

### Wiring point

`ui/search/views.py:search_api` gets three insertions:
1. Parse new request params: `cache_mode`, `sim_threshold`.
2. Before `embed_text(q)` + Milvus search: if `cache_mode != "off"` and `rerank == "none"`, call `cache.lookup(...)`. On hit, build response from cached items (rerun `kneedle_cut` on cached scores) and return early with `cache` field set.
3. After successful main search: if `cache_mode != "off"` and `rerank == "none"`, call `cache.store(...)` with the raw items.

`search/apps.py:SearchConfig.ready()` calls `semantic_cache.init()` after `milvus_client.init()`.

## Data flow

```
client request
   │
   ▼
parse params → normalize_query(q) → q_norm
              → build_filter_key(store, categories, top_k) → filter_key (16-hex sha256)
   │
   ▼
if cache_mode == "off" OR rerank != "none":
    skip lookup; go to main search
else:
    redis_key = "qc:" + filter_key + ":" + sha256(q_norm)[:16]
    cache.lookup(q_norm, filter_key, mode, sim_threshold) -> LookupResult:
        ├─ mode in (exact, both): redis_cache.get(redis_key) → hit → return {hit, source="redis", vec=None}
        ├─ mode in (semantic, both): vec = query_embed_client.embed(q_norm)
        │                            semantic_cache.search(vec, filter_key, threshold) → hit → return {hit, source="milvus", vec}
        │                            miss → return {hit=None, source=None, vec}   # carry vec for store
        └─ else: return {hit=None, source=None, vec=None}
   │
   ▼ (on hit)
build response from payload, rerun kneedle on cached scores, add cache="redis"|"milvus", return
   │
   ▼ (on miss)
embed_text(q) + Milvus main search (existing code path, unchanged)
   │
   ▼
if cache_mode != "off" AND rerank == "none":
    cache.store(q_norm, filter_key, mode, payload, vec=lookup_result.vec):
        - redis_cache.set(redis_key, payload, ttl=REDIS_CACHE_TTL_SEC)
        - if vec is None: vec = query_embed_client.embed(q_norm)
        - semantic_cache.insert(q_norm, vec, filter_key, top_k, payload)
        (errors logged, never raised)
   │
   ▼
return response with cache=null (miss)
```

Embedding-reuse contract: `cache.lookup` computes the query embedding only when needed (mode `semantic` or `both`) and returns it on `LookupResult.vec`. `cache.store` reuses that vector when present; otherwise it embeds on its own. This guarantees the query is embedded at most once per request for the semantic layer.

## Key schemas

### Query normalization

```python
def normalize_query(q: str) -> str:
    return " ".join(q.lower().strip().split())
```

### Filter canonical form

```python
def canonical_filter(store: str, categories: list[str], top_k: int) -> str:
    return json.dumps(
        {"store": store, "categories": sorted(categories), "top_k": top_k},
        ensure_ascii=False, separators=(",", ":"),
    )

def build_filter_key(store, categories, top_k) -> str:
    return sha256(canonical_filter(...).encode()).hexdigest()[:16]   # 64-bit, OK for dev scale
```

### Redis key + value

```
key:   qc:{filter_key}:{sha256(q_norm)[:16]}
value: JSON {
    "query_text": str,
    "filter": {"store", "categories", "top_k"},
    "items": [ { "id", "title", "image_url", "category", "store", "score" }, ... ],
    "total": int,
    "created_at": int
}
TTL:   REDIS_CACHE_TTL_SEC (default 86400 = 24h)
```

### Milvus `query_cache` collection

| field        | type             | notes                                          |
|--------------|------------------|------------------------------------------------|
| `id`         | Int64, PK, auto  |                                                |
| `query_text` | VarChar(256)     | normalized                                     |
| `query_vec`  | FloatVector(384) | sentence-transformer output, L2-normalized; metric = IP (= cosine) |
| `filter_key` | VarChar(16)      | scalar index, equality filter                  |
| `top_k`      | Int64            | redundant w/ filter_key; kept for debug        |
| `payload`    | VarChar(65535)   | JSON ≈ Redis value minus `filter` field        |
| `created_at` | Int64            | unix ts                                        |

- Vector index: HNSW(M=16, efConstruction=200), metric=IP.
- Scalar index: on `filter_key`.
- Search: `coll.search(data=[vec], anns_field='query_vec', limit=1, expr='filter_key == "..."', param={'ef': 32})`. If top-1 distance ≥ `sim_threshold`, treat as hit.
- Insert: if serialized `payload` > 65535 bytes (top_k=2000 edge case), skip the Milvus insert (still write Redis); log warning.

## Request / response wire format

### Request (existing `GET /api/search/`, two new optional params)

```
?q=best+dad
&top=1000
&rerank=none
&mmr_lambda=0.7
&categories[]=...
&cache_mode=both          # off | exact | semantic | both  (default = CACHE_MODE_DEFAULT)
&sim_threshold=0.98       # 0.90–1.00  (default = QUERY_CACHE_SIM_DEFAULT)
```

Validation:
- `cache_mode` not in the four allowed values → fall back to `CACHE_MODE_DEFAULT`.
- `sim_threshold` outside `[0.90, 1.00]` or unparseable → fall back to `QUERY_CACHE_SIM_DEFAULT`.

### Response (one new field)

```json
{
  "items": [...],
  "total": 850,
  "cut_at": 42,
  "elbow_score": 0.71,
  "rerank": "none",
  "cache": "redis"        // "redis" | "milvus" | null
}
```

- `cache == "redis"` → exact hit.
- `cache == "milvus"` → semantic hit (top-1 above threshold).
- `cache == null` → miss (or `cache_mode == "off"`, or `rerank != "none"`).

## Cheat-menu UI

Add to `ui/search/templates/search/index.html` inside the existing cheat panel:

```
Cache mode      [ both    ▼ ]   <select id="cacheMode">
Sim threshold   [ 0.98 ──●── ]   <input type="range" id="simThreshold" min="0.90" max="1.00" step="0.01">
```

- `cacheMode` options: `off`, `exact`, `semantic`, `both`. Default `both`.
- `simThreshold`: numeric label updates live. Disabled when `cacheMode` is `off` or `exact`.
- Both values appended to the search URL by the existing `URLSearchParams` builder.

Status bar suffix: `· cache=redis` (or `milvus`, `miss`). Hidden when `cacheMode == off`.

## Settings (ui/tib/settings.py)

```python
REDIS_URL                  = os.getenv("REDIS_URL", "redis://localhost:6379/0")
REDIS_CACHE_TTL_SEC        = int(os.getenv("REDIS_CACHE_TTL_SEC", "86400"))
QUERY_EMBED_URL            = os.getenv("QUERY_EMBED_URL", "http://localhost:8100")
QUERY_CACHE_COLLECTION     = os.getenv("QUERY_CACHE_COLLECTION", "query_cache")
QUERY_CACHE_SIM_DEFAULT    = float(os.getenv("QUERY_CACHE_SIM_DEFAULT", "0.98"))
CACHE_MODE_DEFAULT         = os.getenv("CACHE_MODE_DEFAULT", "both")
```

Docker-compose UI service receives: `REDIS_URL=redis://redis:6379/0`, `QUERY_EMBED_URL=http://query-embed:8000`.

## query-embed service layout

New folder `query-embed/`:

```
query-embed/
├── Dockerfile          # python:3.12-slim base, pip install fastapi sentence-transformers
├── requirements.txt
├── app/
│   └── main.py         # FastAPI app, POST /embed -> {"vec": [...]}
└── .dockerignore
```

- Model loaded once at startup via lifespan context.
- `/embed` payload: `{"text": "..."}`; response: `{"vec": [...]}` (384 floats, L2-normalized).
- Single endpoint, single worker. No batching for v1.
- Health: `GET /docs` (FastAPI built-in) — same pattern as fg-clip-2 healthcheck.

## docker-compose.yml changes

Two new services on the existing `tib-net` network:

```yaml
redis:
  image: redis:7-alpine
  container_name: tib-redis
  command: ["redis-server", "--save", "", "--appendonly", "no"]  # disposable
  healthcheck:
    test: ["CMD", "redis-cli", "ping"]
    interval: 10s
  networks: [tib-net]

query-embed:
  build:
    context: ./query-embed
  container_name: tib-query-embed
  healthcheck:
    test: ["CMD", "python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8000/docs', timeout=5)"]
    interval: 30s
    start_period: 60s
  networks: [tib-net]
```

`ui` service gets `REDIS_URL` and `QUERY_EMBED_URL` env vars, plus `depends_on: [redis, query-embed]` (condition `service_healthy` for query-embed; `service_started` for redis since it's fast).

## Error handling

| failure mode                              | behavior                                            |
|-------------------------------------------|-----------------------------------------------------|
| Redis connection refused / timeout        | log `cache_redis_error`, lookup returns None, store no-ops |
| query-embed HTTP error                    | log `cache_embed_error`, semantic lookup returns None |
| Milvus query_cache search error           | log `cache_milvus_error`, semantic lookup returns None |
| Milvus query_cache insert error           | log `cache_milvus_insert_error`, store no-ops      |
| `payload` > 65535 bytes for Milvus insert | log `cache_payload_too_large`, skip Milvus insert (still write Redis) |

Cache is best-effort. The main search path runs regardless.

## Tests (ui/search/tests.py)

Unit-level (no external services):
- `normalize_query` variants → same output
- `canonical_filter` with `categories=[A,B]` vs `[B,A]` → same `filter_key`
- Invalid `cache_mode` / `sim_threshold` → fall back to defaults
- `cache.lookup` returns `None` when both backing clients raise (resilience)
- `cache.store` no-ops on backing errors

Integration (mock Redis + mock semantic_cache):
- Mode `off` → no lookup, no store
- Mode `exact` → only Redis is touched
- Mode `semantic` → only Milvus query_cache + query-embed are touched
- Mode `both` → Redis first; on Redis miss, Milvus is tried
- After miss + main search, both layers are written
- Rerank `cluster`/`mmr` skips cache entirely

`search_api` end-to-end (existing `TestClient` style):
- Pre-populated Redis → search returns `cache: "redis"`
- Pre-populated query_cache → search returns `cache: "milvus"`

## Open questions (intentional, deferred)

- Should `sim_threshold = 1.00` short-circuit to Redis-only behavior? (Currently: still calls query-embed; wasted compute but consistent.) Will revisit if it shows up in profiling.
- Should the semantic layer also use the *same* model as fg-clip-2 for cross-modal queries (e.g. cache image-similarity queries)? Out of scope — search_api today is text-only.
