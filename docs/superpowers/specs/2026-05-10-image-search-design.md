# Image Search by Text — Design Spec

**Date**: 2026-05-10
**Status**: Approved (sections 1–6)

## 1. Goal

Wire `product.csv` (3466 clipart rows) into an end-to-end semantic image-search system: text query → vector search over precomputed FG-CLIP2 image embeddings → filtered + score-elbow-truncated grid in the existing Django UI.

Four runtime services on one Docker network (`tib-net`):

```
ui (Django) ──HTTP──▶ fg-clip-2 (FastAPI, GPU)
   │
   └──gRPC──▶ milvus (standalone) ──▶ etcd, minio

[offline, host GPU]  script/index.py ──gRPC──▶ milvus
```

Indexing is offline (host GPU + cu128, run on demand). Query path is fully containerized.

## 2. Architecture decisions

| # | Decision | Rationale |
|---|---|---|
| 1 | Milvus standalone + separate etcd + minio (3 containers) | Official supported topology; durable volumes |
| 2 | Script imports `EmbeddingService` via `PYTHONPATH=../fg-clip-2` | Single source of truth for model loading; no duplication |
| 3 | Django talks to Milvus directly via `pymilvus` | One endpoint; no rationale for an extra search-service tier |
| 4 | Indexing runs on host (not containerized) | Host already has GPU+cu128; no NVIDIA Container Toolkit setup |
| 5 | Score break-point = Kneedle (elbow) | User pick; convex+decreasing curve fits FG-CLIP IP scores |
| 6 | Filter-then-search via Milvus `expr=` + scalar `INVERTED` index | Better than post-filter when category set is small |
| 7 | Background visualization via CSS only (`#7f7f7f` + checkerboard) | No server-side preprocess for display; matches "thay nền khi cần thiết" |

## 3. Milvus collection schema

**Name**: `cliparts`

| Field | Type | Index | Source |
|---|---|---|---|
| `clipart_id` | INT64 (PK) | — | `product.csv:clipart_id` |
| `embedding` | FLOAT_VECTOR(768) | HNSW (M=16, efConstruction=200), metric=IP | FG-CLIP2 image features, L2-normalized |
| `store` | VARCHAR(64) | INVERTED | hardcoded `"Sample User"` |
| `category` | VARCHAR(256) | INVERTED | `product.csv:clipart_category_name` |
| `clipart_name` | VARCHAR(512) | — | `product.csv:clipart_name` |
| `url` | VARCHAR(1024) | — | `product.csv:url` |

Search params: `metric_type=IP`, `params={"ef": 256}`, `limit=1000`. Cosine via IP because vectors are unit-normalized in `EmbeddingService.embed_images`.

`ensure_collection` asserts `collection.indexes[0].params["index_type"] == "HNSW"` to fail-fast on misconfig.

## 4. Indexing pipeline (`script/`)

### Layout

```
script/
├── README.md
├── .env.example
├── requirements.txt           # pymilvus, kneed, Pillow, requests, python-dotenv, numpy
│                              # + torch==2.9.1 torchvision==0.24.1 (cu128 index URL)
├── settings.py                # Settings dataclass, env-driven
├── preprocess.py              # 4 functions ported from crop.ipynb
├── milvus_client.py           # connect, ensure_collection, upsert, query existing ids
├── index.py                   # CLI entry: --csv, --rebuild, --batch-size, --limit
└── tests/
    └── test_preprocess.py     # synthetic-image unit tests
```

### Preprocess pipeline (per image)

Verbatim from `crop.ipynb`:

1. `_detect_method_2(rgba)` → bool: transparent area > 5%.
2. If true, `_apply_method_2(rgba, bg=(127,127,127))` → composite over gray.
3. `crop_to_content_ignore_solid_bg(img, tolerance=15, expand_px=24)` → tight crop.
4. `enhance_after_crop(img, upscale=1.5, contrast=1.1, radius=1.2, percent=180, threshold=2)`.

### `index.py` flow (idempotent upsert)

1. Load `Settings` from `.env`.
2. `ensure_collection(rebuild=args.rebuild)` — drop+recreate if rebuild, else create-if-missing with HNSW + INVERTED indexes.
3. Read `product.csv`, fill `store="Sample User"`.
4. `existing_ids = milvus_client.query_existing_ids()`. Skip rows whose `clipart_id ∈ existing_ids` unless `--rebuild`.
5. Batch the remainder (default 16 — fits 8 GB GPU for `fg-clip2-base` fp16).
6. For each batch:
   - **Sequential download** with throttling: per-request delay `DOWNLOAD_DELAY_MS=150 ± DOWNLOAD_DELAY_JITTER_MS=50` (random uniform). On HTTP 429/5xx, exponential backoff (1s, 2s, 4s) within `DOWNLOAD_RETRIES=2` budget. Skip on persistent failure, count into `failed`.
   - PIL `Image.open(...).convert("RGBA")`.
   - Apply preprocess pipeline above.
   - `EmbeddingService.embed_images([...], normalize=True)` → vectors.
   - `collection.upsert([ids, vectors, stores, categories, names, urls])`.
7. `collection.flush()`. Log final `embedded / skipped / failed` counts.

### `.env.example`

```
MILVUS_HOST=localhost
MILVUS_PORT=19530
MILVUS_COLLECTION=cliparts
CSV_PATH=../product.csv
STORE_NAME=Sample User
BATCH_SIZE=16
DOWNLOAD_TIMEOUT=15
DOWNLOAD_RETRIES=2
DOWNLOAD_DELAY_MS=150
DOWNLOAD_DELAY_JITTER_MS=50

MODEL_ID=qihoo360/fg-clip2-base
DEVICE_PREF=cuda
TORCH_DTYPE=float16
ATTN_IMPLEMENTATION=sdpa
```

`script/index.py` injects `fg-clip-2/` into `sys.path` programmatically so `EmbeddingService` import works without touching shell `PYTHONPATH`:

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "fg-clip-2"))
from app.model_service import EmbeddingService
from app.config import Settings as FgclipSettings
```

### Failure modes

| Failure | Behavior |
|---|---|
| URL 4xx (not 429) | log `WARNING url_download_failed`, count `failed`, continue |
| URL 429 / 5xx | exponential backoff up to `DOWNLOAD_RETRIES`; then `failed` |
| Preprocess raise | log + `failed`, continue |
| Milvus connect | fail-fast, exit non-zero |
| GPU OOM | reduce `BATCH_SIZE` and rerun (idempotent, already-embedded rows skipped) |

## 5. Search pipeline (Django)

### Endpoints

```
GET /                                                    → search/index.html
GET /api/filters/                                        → {"stores": [...], "categories": [...]}
GET /api/search/?q=<text>&stores[]=...&categories[]=...  → {"items":[...], "total":N, "cut_at":K, "elbow_score":float}
```

### `/api/filters/`

- `stores`: hardcoded `["Sample User"]`.
- `categories`: `collection.query(expr='store == "Sample User"', output_fields=["category"], limit=16384)` → `sorted(set(...))`.
- In-process cache, 5-minute TTL.

### `/api/search/` flow

1. Validate `q` (non-empty, max 256 chars). Empty → 400.
2. POST `http://fg-clip-2:8000/embeddings/text` with `{"texts":[q],"walk_type":"short","normalize":true}`. Timeout 10s; on failure → 503.
3. Build `expr` (use `ensure_ascii=False` so non-ASCII categories like `"weiß"` aren't unicode-escaped — Milvus compares against literal strings in the field):
   ```
   parts = ['store == "Sample User"']
   if categories:
       parts.append(f'category in {json.dumps(categories, ensure_ascii=False)}')
   expr = " && ".join(parts)
   ```
4. `collection.search(data=[vec], anns_field="embedding", param={"metric_type":"IP","params":{"ef":256}}, limit=1000, expr=expr, output_fields=["clipart_id","clipart_name","url","category"])`.
5. **Kneedle cut** on descending scores (`ui/search/kneedle.py`):
   ```python
   from kneed import KneeLocator

   def cut(scores: list[float]) -> tuple[int, float | None]:
       """Return (cut_index, score_at_elbow). Cut_index is exclusive end of slice."""
       n = len(scores)
       if n < 20:
           return n, None
       kl = KneeLocator(range(n), scores, curve="convex", direction="decreasing", S=1.0)
       knee = kl.knee
       if knee is None or knee <= 0:        # explicit None check; 0 = degenerate elbow → keep all
           return n, None
       return knee, scores[knee]
   ```
   View calls it as:
   ```python
   from .kneedle import cut as kneedle_cut
   cut_at, elbow_score = kneedle_cut([h.distance for h in hits])
   items = hits[:cut_at]
   ```
6. Response: `{"items":[{"id","title","image_url","category","store","score"}, ...], "total":len(hits), "cut_at":cut_at, "elbow_score":elbow_score}`. `elbow_score` is `null` when no clear elbow was found (degenerate or short result).

### Module layout — `ui/search/`

```
search/
├── apps.py             # AppConfig.ready() → milvus connect
├── views.py            # search (HTML), filter_api, search_api
├── urls.py
├── milvus_client.py    # singleton Collection
├── embed_client.py     # POST → fg-clip-2; retry once on connection error
├── kneedle.py          # cut(scores: list[float]) -> tuple[int, float|None]; pure
├── tests.py            # kneedle unit + view tests with mocks
└── templates/search/index.html  # rewritten
```

`kneedle.py` is dependency-free (only `kneed`); unit-testable without Milvus.

### Django settings additions

```python
MILVUS_HOST       = os.getenv("MILVUS_HOST", "localhost")
MILVUS_PORT       = int(os.getenv("MILVUS_PORT", "19530"))
MILVUS_COLLECTION = os.getenv("MILVUS_COLLECTION", "cliparts")
FGCLIP_URL        = os.getenv("FGCLIP_URL", "http://localhost:8000")
SEARCH_TOP_K      = int(os.getenv("SEARCH_TOP_K", "1000"))
SEARCH_EF         = int(os.getenv("SEARCH_EF", "256"))
```

## 6. UI template

Single `ui/search/templates/search/index.html`, inline CSS+JS (matches existing style — no build pipeline).

**Layout**:
- Top bar: search input + Search button. Store dropdown disabled-locked to "Sample User". Category multi-select chips below (loaded from `/api/filters/`).
- Status line: `N results · cut@K/1000 · elbow=score`.
- Image grid: tiles with checkerboard + `#7f7f7f` background so transparent PNGs from CDN are visible.

**JS**:
- On load → `GET /api/filters/` → render chips, lock store dropdown.
- On Search/Enter → `GET /api/search/` → render grid + status. No pagination (kneedle already truncated).
- Empty `q` → empty state, do not call API.

**CSS**:
```css
.image-tile {
    background-color: #7f7f7f;
    background-image:
      linear-gradient(45deg, #888 25%, transparent 25%),
      linear-gradient(-45deg, #888 25%, transparent 25%),
      linear-gradient(45deg, transparent 75%, #888 75%),
      linear-gradient(-45deg, transparent 75%, #888 75%);
    background-size: 20px 20px;
    background-position: 0 0, 0 10px, 10px -10px, 10px 0;
}
```

Non-transparent images cover the background entirely → "bg only when needed" effect for free.

## 7. Repo file layout

```
simple_search_tib/
├── CLAUDE.md
├── docker-compose.yml          # NEW: 4-service orchestration on tib-net
├── .env.example                # NEW: shared env
├── product.csv
├── crop.ipynb
├── docs/superpowers/specs/2026-05-10-image-search-design.md   # this file
│
├── fg-clip-2/
│   ├── app/...                 # unchanged
│   ├── tests/test_api.py       # unchanged
│   ├── requirements-common.txt # RENAMED from requirements.txt (matches Dockerfile COPY)
│   ├── .env.example            # NEW (matches Dockerfile COPY)
│   └── (rest unchanged)
│
├── ui/
│   ├── Dockerfile              # NEW
│   ├── requirements.txt        # + pymilvus>=2.4, httpx>=0.28, kneed>=0.8
│   ├── tib/settings.py         # + MILVUS_*, FGCLIP_URL from env
│   └── search/                 # rewrite per Section 5; remove mock_data.py
│
└── script/                     # NEW per Section 4
    ├── README.md
    ├── .env.example
    ├── requirements.txt
    ├── settings.py
    ├── preprocess.py
    ├── milvus_client.py
    ├── index.py
    └── tests/test_preprocess.py
```

**Two pre-existing build-break fixes** in `fg-clip-2/`:
- Rename `requirements.txt` → `requirements-common.txt` (Dockerfiles already `COPY` this name).
- Add `.env.example` (empty file is fine; Dockerfiles `COPY` this name).

## 8. Docker compose

`docker-compose.yml` services on `tib-net`:

| Service | Image / build | Ports (host) | Healthcheck |
|---|---|---|---|
| `etcd` | `quay.io/coreos/etcd:v3.5.16` | — | `etcdctl endpoint health` |
| `minio` | `minio/minio:RELEASE.2024-12-18T13-15-44Z` | — | `/minio/health/live` |
| `milvus` | `milvusdb/milvus:v2.5.4` | `19530` | `:9091/healthz` (start_period 90s) |
| `fg-clip-2` | build `./fg-clip-2/Dockerfile.gpu` | — | open `:8000/docs` (start_period 120s) |
| `ui` | build `./ui/Dockerfile` | `8080` | — |

Dependencies: `milvus.depends_on=[etcd healthy, minio healthy]`; `ui.depends_on=[milvus healthy, fg-clip-2 healthy]`.

`fg-clip-2` mounts `hf_cache:/root/.cache/huggingface` to avoid re-downloading the 2 GB checkpoint on rebuild. GPU reservation: `nvidia` driver, count 1, capabilities `[gpu]`.

`ui/Dockerfile`:
```dockerfile
FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
EXPOSE 8000
CMD ["python", "manage.py", "runserver", "0.0.0.0:8000"]
```

`runserver` is acceptable for this internal demo. Production would swap in gunicorn + collectstatic.

**Port allocation**:
- `8080` → UI (avoids clash with `fg-clip-2/docker-compose.gpu.yml` running independently).
- `19530` → Milvus (host script needs this).
- `8000` only inside `tib-net`; UI calls `http://fg-clip-2:8000` via Docker DNS.

## 9. Operator workflow

```bash
# 1. Bring up infra
docker compose up -d

# 2. First-time index (host GPU)
cd script
cp .env.example .env
python -m venv .venv
.venv/bin/pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
.venv/bin/python index.py --csv ../product.csv

# 3. Open browser
open http://localhost:8080
```

Re-runs of `index.py` are idempotent. Use `--rebuild` to drop+recreate, `--limit N` for smoke tests.

## 10. Testing strategy

| Layer | Test | Dependencies |
|---|---|---|
| `script/preprocess.py` | unit on synthetic PIL images (transparent quadrant, solid bg) | none |
| `ui/search/kneedle.py` | unit: empty list, `<20`, linear, clear elbow | `kneed` |
| `ui/search/views.py` | view tests with `unittest.mock` for `Collection` and `embed_client` | Django + mocks |
| `fg-clip-2/tests/test_api.py` | existing, unchanged | `FakeEmbeddingService` |
| Manual smoke E2E | `docker compose up` → `index.py --limit 50` → search in browser | full stack |

## 11. Out of scope

- Authentication / multi-tenancy (the `store` field is a placeholder for future expansion).
- Pagination on search results (kneedle already truncates).
- Re-ranking, query expansion, or hybrid (BM25+vector) retrieval.
- Production-grade deploy (TLS, gunicorn, secret management, log aggregation).
- Image search by image upload (only text→image direction is in scope).
