# Image Search by Text — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Wire `product.csv` (3466 cliparts) into a containerized text-to-image semantic search system: indexing script (host GPU + cu128) → Milvus HNSW → Django UI talking to fg-clip-2 FastAPI service over a shared Docker network.

**Architecture:** Four services on `tib-net`: `etcd`, `minio`, `milvus`, `fg-clip-2`, `ui`. Indexing runs offline from host. Query path: UI → fg-clip-2 (text embed) → Milvus (filtered HNSW search) → Kneedle elbow cut → JSON to template.

**Tech Stack:** Python 3.12, Django 6, FastAPI, PyTorch 2.9.1+cu128, transformers, pymilvus 2.4+, kneed, PIL, Docker Compose v2, Milvus v2.5.4 standalone.

**Spec:** [`docs/superpowers/specs/2026-05-10-image-search-design.md`](../specs/2026-05-10-image-search-design.md)

**Note on git:** The repo is not currently a git repository. Task 0 initializes it. Subsequent tasks include commits as checkpoints. If you skip Task 0, also skip the `git commit` steps in later tasks.

---

## File Structure

**Created:**
- `.gitignore`, `docker-compose.yml`, `.env.example` (root)
- `fg-clip-2/.env.example`
- `script/{README.md, .env.example, requirements.txt, settings.py, preprocess.py, milvus_client.py, index.py, tests/test_preprocess.py, tests/__init__.py}`
- `ui/Dockerfile`
- `ui/search/{milvus_client.py, embed_client.py, kneedle.py}`

**Modified:**
- `fg-clip-2/requirements.txt` → renamed to `requirements-common.txt`
- `ui/requirements.txt` (add deps)
- `ui/tib/settings.py` (env-driven Milvus + FGCLIP_URL)
- `ui/search/{apps.py, views.py, urls.py, tests.py, templates/search/index.html}`
- `ui/search/mock_data.py` → deleted
- `CLAUDE.md` (remove the "build break" gotcha after fix)

---

## Task 0: Initialize git + baseline commit

**Files:**
- Create: `.gitignore`

- [ ] **Step 1: Create `.gitignore`**

```gitignore
# Python
__pycache__/
*.py[cod]
*.egg-info/
.venv/
venv/

# IDE
.vscode/
.idea/

# Env files (keep .env.example)
.env
*/.env

# Django
ui/db.sqlite3

# Script artifacts
script/cache/

# OS
.DS_Store
```

- [ ] **Step 2: Init repo, baseline commit**

Run from `/home/anhnt2112/Documents/simple_search_tib`:

```bash
git init -b main
git add -A
git commit -m "Initial commit: existing fg-clip-2 service, Django UI scaffold, CLAUDE.md, design spec"
```

Expected: commit succeeds with the spec, CLAUDE.md, fg-clip-2 sources, ui sources, product.csv, crop.ipynb in the tree.

---

## Task 1: Fix fg-clip-2 build-break (rename + .env.example)

**Files:**
- Rename: `fg-clip-2/requirements.txt` → `fg-clip-2/requirements-common.txt`
- Create: `fg-clip-2/.env.example`
- Modify: `CLAUDE.md` (remove the "Known gotchas" line about missing files)

- [ ] **Step 1: Rename requirements file**

```bash
git mv fg-clip-2/requirements.txt fg-clip-2/requirements-common.txt
```

- [ ] **Step 2: Create `fg-clip-2/.env.example`**

```bash
# fg-clip-2 service env (loaded by docker-compose --env-file)
APP_ENV=dev
LOG_LEVEL=INFO
MODEL_ID=qihoo360/fg-clip2-base
DEVICE_PREF=auto
TORCH_DTYPE=auto
ATTN_IMPLEMENTATION=sdpa
TEXT_DEFAULT_WALK_TYPE=short
TEXT_MAX_LENGTH_SHORT=64
TEXT_MAX_LENGTH_LONG=196
IMAGE_MAX_NUM_PATCHES=256
MAX_BATCH_SIZE=32
UVICORN_HOST=0.0.0.0
UVICORN_PORT=8000
UVICORN_WORKERS=1
UVICORN_LIMIT_CONCURRENCY=32
UVICORN_TIMEOUT_KEEP_ALIVE=5
```

- [ ] **Step 3: Verify Dockerfile build context resolves**

Run:

```bash
docker build -f fg-clip-2/Dockerfile.cpu fg-clip-2/ --target build 2>&1 | head -30 || true
# Or if --target unsupported:
docker build -f fg-clip-2/Dockerfile.cpu fg-clip-2/ -t fgclip2:test 2>&1 | head -10
```

Expected: build proceeds past the COPY steps without "file not found" errors. (Full build is heavy; abort with Ctrl+C after the COPY step succeeds.)

- [ ] **Step 4: Update CLAUDE.md to remove the gotcha**

Replace the "Known gotchas" section in `CLAUDE.md` with this trimmed version:

```markdown
### Known gotchas

- `trust_remote_code=True` is required — the FG-CLIP2 repo registers a custom `Fgclip2Model` class. Don't remove this flag.
```

(Removes the bullet about `requirements-common.txt` and `.env.example` missing — they now exist.)

- [ ] **Step 5: Commit**

```bash
git add fg-clip-2/requirements-common.txt fg-clip-2/.env.example CLAUDE.md
git commit -m "fix(fg-clip-2): align dockerfile inputs (rename requirements, add .env.example)"
```

---

## Task 2: Root docker-compose.yml + .env.example (infra services only)

**Files:**
- Create: `docker-compose.yml`
- Create: `.env.example`

- [ ] **Step 1: Write `docker-compose.yml` (etcd + minio + milvus only for now)**

```yaml
services:
  etcd:
    image: quay.io/coreos/etcd:v3.5.16
    container_name: tib-etcd
    environment:
      - ETCD_AUTO_COMPACTION_MODE=revision
      - ETCD_AUTO_COMPACTION_RETENTION=1000
      - ETCD_QUOTA_BACKEND_BYTES=4294967296
      - ETCD_SNAPSHOT_COUNT=50000
    volumes:
      - etcd_data:/etcd
    command: etcd -advertise-client-urls=http://etcd:2379 -listen-client-urls=http://0.0.0.0:2379 --data-dir /etcd
    healthcheck:
      test: ["CMD", "etcdctl", "endpoint", "health"]
      interval: 30s
      timeout: 20s
      retries: 3
    networks: [tib-net]

  minio:
    image: minio/minio:RELEASE.2024-12-18T13-15-44Z
    container_name: tib-minio
    environment:
      MINIO_ROOT_USER: minioadmin
      MINIO_ROOT_PASSWORD: minioadmin
    volumes:
      - minio_data:/minio_data
    command: minio server /minio_data
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:9000/minio/health/live"]
      interval: 30s
      timeout: 20s
      retries: 3
    networks: [tib-net]

  milvus:
    image: milvusdb/milvus:v2.5.4
    container_name: tib-milvus
    command: ["milvus", "run", "standalone"]
    environment:
      ETCD_ENDPOINTS: etcd:2379
      MINIO_ADDRESS: minio:9000
    depends_on:
      etcd:
        condition: service_healthy
      minio:
        condition: service_healthy
    ports:
      - "19530:19530"
    volumes:
      - milvus_data:/var/lib/milvus
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:9091/healthz"]
      interval: 30s
      start_period: 90s
      timeout: 20s
      retries: 3
    networks: [tib-net]

volumes:
  etcd_data: {}
  minio_data: {}
  milvus_data: {}

networks:
  tib-net:
    driver: bridge
```

- [ ] **Step 2: Write root `.env.example`**

```bash
# UI port on host
UI_HOST_PORT=8080

# Milvus host port (also used by host-side script/index.py)
MILVUS_HOST_PORT=19530

# Shared collection name
MILVUS_COLLECTION=cliparts
```

- [ ] **Step 3: Validate compose syntax**

Run:

```bash
docker compose config > /dev/null && echo OK
```

Expected: `OK` printed.

- [ ] **Step 4: Commit**

```bash
git add docker-compose.yml .env.example
git commit -m "infra: add Milvus standalone (etcd+minio+milvus) on tib-net"
```

---

## Task 3: Bring up Milvus and verify connectivity

**Files:** none modified (manual verification step).

- [ ] **Step 1: Start infra services**

```bash
docker compose up -d etcd minio milvus
```

- [ ] **Step 2: Wait for Milvus healthy**

```bash
for i in $(seq 1 30); do
  status=$(docker inspect --format '{{.State.Health.Status}}' tib-milvus 2>/dev/null || echo "starting")
  echo "[$i] milvus health: $status"
  [ "$status" = "healthy" ] && break
  sleep 5
done
```

Expected: status reaches `healthy` within ~2 minutes.

- [ ] **Step 3: Smoke-test pymilvus connection from host**

Run:

```bash
python3 -c "
import subprocess, sys
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--quiet', 'pymilvus>=2.4'])
from pymilvus import connections, utility
connections.connect('default', host='localhost', port='19530')
print('connected, server version:', utility.get_server_version())
"
```

Expected: prints `connected, server version: v2.5.x`.

---

## Task 4: Script skeleton (settings, env, requirements, README)

**Files:**
- Create: `script/README.md`
- Create: `script/.env.example`
- Create: `script/requirements.txt`
- Create: `script/settings.py`
- Create: `script/__init__.py` (empty)

- [ ] **Step 1: Create `script/__init__.py`**

```python
```

(Empty file — makes `script` an importable package.)

- [ ] **Step 2: Write `script/requirements.txt`**

```
pymilvus>=2.4,<3
kneed>=0.8
Pillow==12.2.0
requests>=2.31
python-dotenv>=1.0
numpy>=1.26
transformers>=4.57,<5
torch==2.9.1
torchvision==0.24.1
```

(Torch is installed via `--extra-index-url https://download.pytorch.org/whl/cu128` at install time, see README.)

- [ ] **Step 3: Write `script/.env.example`**

```bash
# Milvus connection (from host, going to docker-compose-exposed port)
MILVUS_HOST=localhost
MILVUS_PORT=19530
MILVUS_COLLECTION=cliparts

# Data
CSV_PATH=../product.csv
STORE_NAME=Sample User
BATCH_SIZE=16

# CDN download throttling
DOWNLOAD_TIMEOUT=15
DOWNLOAD_RETRIES=2
DOWNLOAD_DELAY_MS=150
DOWNLOAD_DELAY_JITTER_MS=50

# FG-CLIP2 model (reuses fg-clip-2/app/config.py defaults)
MODEL_ID=qihoo360/fg-clip2-base
MODEL_REVISION=
DEVICE_PREF=cuda
TORCH_DTYPE=float16
ATTN_IMPLEMENTATION=sdpa
TEXT_MAX_LENGTH_SHORT=64
TEXT_MAX_LENGTH_LONG=196
IMAGE_MAX_NUM_PATCHES=256
MAX_BATCH_SIZE=32
```

- [ ] **Step 4: Write `script/settings.py`**

```python
"""Indexing-script settings, env-driven (mirrors fg-clip-2/app/config.py pattern)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal


@dataclass(slots=True)
class Settings:
    milvus_host: str = os.getenv("MILVUS_HOST", "localhost")
    milvus_port: int = int(os.getenv("MILVUS_PORT", "19530"))
    milvus_collection: str = os.getenv("MILVUS_COLLECTION", "cliparts")

    csv_path: str = os.getenv("CSV_PATH", "../product.csv")
    store_name: str = os.getenv("STORE_NAME", "Sample User")
    batch_size: int = int(os.getenv("BATCH_SIZE", "16"))

    download_timeout: int = int(os.getenv("DOWNLOAD_TIMEOUT", "15"))
    download_retries: int = int(os.getenv("DOWNLOAD_RETRIES", "2"))
    download_delay_ms: int = int(os.getenv("DOWNLOAD_DELAY_MS", "150"))
    download_delay_jitter_ms: int = int(os.getenv("DOWNLOAD_DELAY_JITTER_MS", "50"))

    # Forwarded to fg-clip-2's Settings via env (since EmbeddingService reads os.getenv)
    model_id: str = os.getenv("MODEL_ID", "qihoo360/fg-clip2-base")
    device_pref: Literal["auto", "cuda", "cpu"] = os.getenv("DEVICE_PREF", "cuda")  # type: ignore[assignment]

    @property
    def csv_abs_path(self) -> Path:
        p = Path(self.csv_path)
        if p.is_absolute():
            return p
        return (Path(__file__).resolve().parent / p).resolve()
```

- [ ] **Step 5: Write `script/README.md`**

````markdown
# Indexing script

Offline pipeline that downloads cliparts from `product.csv`, preprocesses them
(crop + composite + sharpen, see `crop.ipynb`), embeds them with FG-CLIP2 on a
local GPU, and upserts vectors into Milvus.

## Setup (host with NVIDIA GPU + cu128 driver)

```bash
cd script
cp .env.example .env
python3.12 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

## Run

Make sure Milvus is up first (`docker compose up -d milvus` from repo root).

```bash
# Smoke test — index 50 rows
.venv/bin/python index.py --csv ../product.csv --limit 50

# Full index (idempotent — re-running skips already-embedded clipart_id)
.venv/bin/python index.py --csv ../product.csv

# Drop and rebuild collection from scratch
.venv/bin/python index.py --csv ../product.csv --rebuild
```

## Tests

```bash
.venv/bin/python -m pytest tests/ -v
```
````

- [ ] **Step 6: Verify settings module imports**

Run:

```bash
cd /home/anhnt2112/Documents/simple_search_tib
python3 -c "
import sys
sys.path.insert(0, 'script')
from settings import Settings
s = Settings()
print('milvus:', s.milvus_host, s.milvus_port, s.milvus_collection)
print('csv:', s.csv_abs_path)
"
```

Expected: prints the env-resolved values without errors.

- [ ] **Step 7: Commit**

```bash
git add script/
git commit -m "script: skeleton (settings, env example, requirements, README)"
```

---

## Task 5: `script/preprocess.py` with TDD

**Files:**
- Create: `script/tests/__init__.py` (empty)
- Create: `script/tests/test_preprocess.py`
- Create: `script/preprocess.py`

- [ ] **Step 1: Create `script/tests/__init__.py`**

```python
```

- [ ] **Step 2: Write failing tests in `script/tests/test_preprocess.py`**

```python
"""Unit tests for preprocess pipeline. Synthetic images, no network."""
from __future__ import annotations

import numpy as np
from PIL import Image

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from preprocess import (
    detect_needs_bg_replace,
    composite_over_gray,
    crop_to_content_ignore_solid_bg,
    enhance_after_crop,
)


def _checkerboard_rgba(size: int = 64) -> Image.Image:
    """Half-transparent diagonal — triggers detect_needs_bg_replace."""
    arr = np.zeros((size, size, 4), dtype=np.uint8)
    arr[:, :, :3] = 200  # light gray content
    for y in range(size):
        for x in range(size):
            arr[y, x, 3] = 255 if x > y else 0  # half transparent
    return Image.fromarray(arr, mode="RGBA")


def _opaque_rgba(size: int = 64) -> Image.Image:
    arr = np.full((size, size, 4), 200, dtype=np.uint8)
    arr[:, :, 3] = 255
    return Image.fromarray(arr, mode="RGBA")


def test_detect_needs_bg_replace_true_for_transparent():
    img = _checkerboard_rgba()
    assert detect_needs_bg_replace(img) is True


def test_detect_needs_bg_replace_false_for_opaque():
    img = _opaque_rgba()
    assert detect_needs_bg_replace(img) is False


def test_composite_over_gray_makes_transparent_pixels_gray():
    img = _checkerboard_rgba()
    out = composite_over_gray(img, bg=(127, 127, 127))
    arr = np.array(out)
    # Top-left corner: alpha=0 in input → should be (127,127,127)
    assert tuple(arr[0, 0]) == (127, 127, 127)
    # Bottom-right: alpha=255 → should keep original color (200,200,200)
    assert tuple(arr[-1, -1]) == (200, 200, 200)


def test_crop_to_content_ignore_solid_bg_finds_content_box():
    """White 200x200 with a black 40x40 square at (80,80). Crop should be larger
    than the content box (because of expand) but well smaller than the input."""
    arr = np.full((200, 200, 3), 255, dtype=np.uint8)
    arr[80:120, 80:120, :] = 0  # black square
    img = Image.fromarray(arr, mode="RGB")
    out = crop_to_content_ignore_solid_bg(img, tolerance=12, expand_px=10, expand_ratio=0.0)
    w, h = out.size
    # Content is 40x40, expand 10 each side → ~60x60. Allow margin.
    assert 50 <= w <= 80
    assert 50 <= h <= 80


def test_crop_returns_original_when_no_content():
    """All-uniform image → no content detected → returns original."""
    arr = np.full((100, 100, 3), 50, dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    out = crop_to_content_ignore_solid_bg(img, tolerance=5, expand_px=5)
    assert out.size == (100, 100)


def test_enhance_after_crop_upscales():
    img = _opaque_rgba().convert("RGB")
    out = enhance_after_crop(img, upscale=2.0, contrast=1.0, radius=1.0, percent=100, threshold=2)
    assert out.size == (img.size[0] * 2, img.size[1] * 2)
```

- [ ] **Step 3: Run tests to verify they fail**

```bash
cd /home/anhnt2112/Documents/simple_search_tib/script
.venv/bin/python -m pytest tests/test_preprocess.py -v
```

Expected: ImportError (preprocess module doesn't exist yet).

- [ ] **Step 4: Implement `script/preprocess.py`**

Port verbatim from `crop.ipynb`. Renamed `_detect_method_2` → `detect_needs_bg_replace` and `_apply_method_2` → `composite_over_gray` for readability:

```python
"""Image preprocess pipeline — verbatim from crop.ipynb."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


def detect_needs_bg_replace(pil_rgba: Image.Image) -> bool:
    """Return True when the image has substantial transparency that warrants
    flattening over a solid background before crop/embed."""
    rgba = np.array(pil_rgba.convert("RGBA"))
    alpha = rgba[:, :, 3].astype(np.float32)
    h, w = alpha.shape
    fg_mask = alpha > 5
    fg_count = int(fg_mask.sum())
    if fg_count < 20:
        return False
    transparent_ratio = float((~fg_mask).sum()) / max(h * w, 1)
    return transparent_ratio > 0.05


def composite_over_gray(pil_rgba: Image.Image, bg: tuple[int, int, int] = (127, 127, 127)) -> Image.Image:
    """Alpha-composite RGBA over a solid background (default gray 127,127,127)."""
    rgba = np.array(pil_rgba.convert("RGBA")).astype(np.float32)
    rgb = rgba[:, :, :3]
    alpha = rgba[:, :, 3:4] / 255.0
    bg_arr = np.full_like(rgb, bg, dtype=np.float32)
    out = rgb * alpha + bg_arr * (1.0 - alpha)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def crop_to_content_ignore_solid_bg(
    image,
    tolerance: int = 12,
    expand_px: int = 20,
    expand_ratio: float = 0.03,
) -> Image.Image:
    """Crop into the content area, ignoring a solid (mode-color) border.

    Returns the original image if no content is detected.
    """
    if isinstance(image, np.ndarray):
        arr = image
        pil_img = Image.fromarray(image.astype(np.uint8))
    else:
        pil_img = image.convert("RGB")
        arr = np.array(pil_img)

    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)

    h, w = arr.shape[:2]
    if h == 0 or w == 0:
        return pil_img

    border_pixels = np.concatenate(
        [arr[0, :, :], arr[-1, :, :], arr[:, 0, :], arr[:, -1, :]], axis=0
    )
    unique, counts = np.unique(border_pixels.reshape(-1, 3), axis=0, return_counts=True)
    bg_color = unique[np.argmax(counts)].astype(np.int16)

    diff = np.abs(arr.astype(np.int16) - bg_color)
    content_mask = np.any(diff > tolerance, axis=-1)

    ys, xs = np.where(content_mask)
    if len(xs) == 0 or len(ys) == 0:
        return pil_img

    x1, x2 = xs.min(), xs.max()
    y1, y2 = ys.min(), ys.max()

    extra = max(expand_px, int(max(h, w) * expand_ratio))
    x1 = max(0, x1 - extra)
    y1 = max(0, y1 - extra)
    x2 = min(w - 1, x2 + extra)
    y2 = min(h - 1, y2 + extra)

    return pil_img.crop((x1, y1, x2 + 1, y2 + 1))


def enhance_after_crop(
    image: Image.Image,
    upscale: float = 1.4,
    contrast: float = 1.08,
    radius: float = 1.2,
    percent: int = 170,
    threshold: int = 2,
) -> Image.Image:
    """Light upscale + contrast bump + UnsharpMask. Sharpens after crop."""
    img = image.convert("RGB")
    if upscale > 1.0:
        w, h = img.size
        img = img.resize((int(w * upscale), int(h * upscale)), Image.Resampling.LANCZOS)
    img = ImageEnhance.Contrast(img).enhance(contrast)
    img = img.filter(ImageFilter.UnsharpMask(radius=radius, percent=percent, threshold=threshold))
    return img
```

- [ ] **Step 5: Run tests to verify they pass**

```bash
cd /home/anhnt2112/Documents/simple_search_tib/script
.venv/bin/python -m pytest tests/test_preprocess.py -v
```

Expected: 6 tests pass.

- [ ] **Step 6: Commit**

```bash
git add script/preprocess.py script/tests/
git commit -m "script: preprocess pipeline (detect/composite/crop/enhance) with unit tests"
```

---

## Task 6: `script/milvus_client.py` (collection management)

**Files:**
- Create: `script/milvus_client.py`

- [ ] **Step 1: Implement `script/milvus_client.py`**

```python
"""Thin wrapper around pymilvus for the indexing script.

Owns: connect, ensure_collection (HNSW + INVERTED indexes), query existing
clipart_ids, batch upsert.
"""
from __future__ import annotations

import logging
from typing import Iterable

from pymilvus import (
    Collection,
    CollectionSchema,
    DataType,
    FieldSchema,
    connections,
    utility,
)

from settings import Settings

logger = logging.getLogger(__name__)

VECTOR_DIM = 768  # FG-CLIP2 base text/image projection size


def connect(settings: Settings) -> None:
    connections.connect(
        alias="default",
        host=settings.milvus_host,
        port=str(settings.milvus_port),
    )
    logger.info("milvus_connected | host=%s port=%s", settings.milvus_host, settings.milvus_port)


def _build_schema() -> CollectionSchema:
    return CollectionSchema(
        fields=[
            FieldSchema(name="clipart_id", dtype=DataType.INT64, is_primary=True, auto_id=False),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=VECTOR_DIM),
            FieldSchema(name="store", dtype=DataType.VARCHAR, max_length=64),
            FieldSchema(name="category", dtype=DataType.VARCHAR, max_length=256),
            FieldSchema(name="clipart_name", dtype=DataType.VARCHAR, max_length=512),
            FieldSchema(name="url", dtype=DataType.VARCHAR, max_length=1024),
        ],
        description="FG-CLIP2 clipart embeddings",
        enable_dynamic_field=False,
    )


def ensure_collection(settings: Settings, *, rebuild: bool) -> Collection:
    name = settings.milvus_collection
    if rebuild and utility.has_collection(name):
        logger.warning("dropping_collection | name=%s", name)
        utility.drop_collection(name)

    if utility.has_collection(name):
        coll = Collection(name)
        logger.info("collection_exists | name=%s rows=%s", name, coll.num_entities)
    else:
        coll = Collection(name=name, schema=_build_schema())
        logger.info("collection_created | name=%s", name)

    # Vector index — HNSW
    has_vec_index = any(idx.field_name == "embedding" for idx in coll.indexes)
    if not has_vec_index:
        coll.create_index(
            field_name="embedding",
            index_params={
                "index_type": "HNSW",
                "metric_type": "IP",
                "params": {"M": 16, "efConstruction": 200},
            },
        )
        logger.info("created_vector_index | type=HNSW")

    # Scalar indexes — inverted on store + category
    existing_idx_fields = {idx.field_name for idx in coll.indexes}
    for scalar in ("store", "category"):
        if scalar not in existing_idx_fields:
            coll.create_index(field_name=scalar, index_params={"index_type": "INVERTED"})
            logger.info("created_scalar_index | field=%s type=INVERTED", scalar)

    # Fail-fast assertion
    vec_idx = next(idx for idx in coll.indexes if idx.field_name == "embedding")
    assert vec_idx.params.get("index_type") == "HNSW", (
        f"embedding index expected HNSW, got {vec_idx.params}"
    )

    coll.load()
    return coll


def query_existing_ids(coll: Collection) -> set[int]:
    """Page through all clipart_ids already in the collection."""
    out: set[int] = set()
    batch = 16384
    offset = 0
    while True:
        rows = coll.query(
            expr="clipart_id >= 0",
            output_fields=["clipart_id"],
            offset=offset,
            limit=batch,
        )
        if not rows:
            break
        out.update(int(r["clipart_id"]) for r in rows)
        if len(rows) < batch:
            break
        offset += batch
    return out


def upsert_rows(
    coll: Collection,
    rows: Iterable[dict],
) -> int:
    """Upsert a batch. Each row dict needs all schema fields by name. Returns count."""
    rows = list(rows)
    if not rows:
        return 0
    # pymilvus upsert accepts a list of dicts when schema matches.
    coll.upsert(rows)
    return len(rows)
```

- [ ] **Step 2: Smoke-test against the running Milvus**

Run from repo root (Milvus must be up from Task 3):

```bash
cd /home/anhnt2112/Documents/simple_search_tib/script
.venv/bin/python -c "
from settings import Settings
from milvus_client import connect, ensure_collection, query_existing_ids
s = Settings()
connect(s)
coll = ensure_collection(s, rebuild=True)
print('rows:', coll.num_entities)
print('existing_ids:', len(query_existing_ids(coll)))
print('OK')
"
```

Expected: prints `rows: 0`, `existing_ids: 0`, `OK`.

- [ ] **Step 3: Commit**

```bash
git add script/milvus_client.py
git commit -m "script: milvus_client (HNSW + INVERTED index, ensure/query/upsert)"
```

---

## Task 7: `script/index.py` CLI

**Files:**
- Create: `script/index.py`

- [ ] **Step 1: Implement `script/index.py`**

```python
"""Indexing CLI: download → preprocess → embed (GPU) → Milvus upsert.

Usage:
  python index.py --csv ../product.csv [--rebuild] [--limit N] [--batch-size B]
"""
from __future__ import annotations

import argparse
import csv
import io
import logging
import os
import random
import sys
import time
from pathlib import Path
from typing import Iterable

import requests
from PIL import Image
from dotenv import load_dotenv

# Load .env from script/ before any settings module touches os.getenv.
load_dotenv(Path(__file__).resolve().parent / ".env")

# Make fg-clip-2/app importable WITHOUT touching shell PYTHONPATH.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "fg-clip-2"))

from app.config import Settings as FgclipSettings  # noqa: E402
from app.model_service import EmbeddingService  # noqa: E402

from settings import Settings  # noqa: E402
from milvus_client import (  # noqa: E402
    connect,
    ensure_collection,
    query_existing_ids,
    upsert_rows,
)
from preprocess import (  # noqa: E402
    composite_over_gray,
    crop_to_content_ignore_solid_bg,
    detect_needs_bg_replace,
    enhance_after_crop,
)

logger = logging.getLogger("index")


def _setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )


def _read_csv(path: Path, limit: int | None) -> list[dict]:
    rows: list[dict] = []
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
            if limit and len(rows) >= limit:
                break
    return rows


def _download(url: str, settings: Settings) -> bytes | None:
    """Download with throttle + retries. Returns None on persistent failure."""
    backoff = 1.0
    for attempt in range(settings.download_retries + 1):
        try:
            r = requests.get(url, timeout=settings.download_timeout, stream=True)
        except requests.RequestException as exc:
            logger.warning("download_error | url=%s attempt=%s exc=%s", url, attempt, exc)
            if attempt >= settings.download_retries:
                return None
            time.sleep(backoff)
            backoff *= 2
            continue

        if r.status_code == 200:
            return r.content

        if r.status_code == 429 or 500 <= r.status_code < 600:
            logger.warning("download_retryable | url=%s status=%s attempt=%s", url, r.status_code, attempt)
            if attempt >= settings.download_retries:
                return None
            time.sleep(backoff)
            backoff *= 2
            continue

        # Non-retryable 4xx
        logger.warning("download_failed | url=%s status=%s", url, r.status_code)
        return None
    return None


def _polite_sleep(settings: Settings) -> None:
    base = settings.download_delay_ms / 1000.0
    jitter = random.uniform(-settings.download_delay_jitter_ms, settings.download_delay_jitter_ms) / 1000.0
    delay = max(0.0, base + jitter)
    if delay > 0:
        time.sleep(delay)


def _preprocess_image(raw: bytes) -> Image.Image:
    """RGBA → maybe composite over gray → crop → enhance → RGB."""
    rgba = Image.open(io.BytesIO(raw)).convert("RGBA")
    composited = composite_over_gray(rgba) if detect_needs_bg_replace(rgba) else rgba
    cropped = crop_to_content_ignore_solid_bg(composited, tolerance=15, expand_px=24)
    sharpened = enhance_after_crop(cropped, upscale=1.5, contrast=1.1, radius=1.2, percent=180, threshold=2)
    return sharpened.convert("RGB")


def _build_embedding_service() -> EmbeddingService:
    """Construct fg-clip-2's EmbeddingService directly. Settings come from the
    shared os.environ — `script/.env` was already loaded above."""
    fg_settings = FgclipSettings()
    logger.info(
        "loading_model | model_id=%s device_pref=%s dtype=%s",
        fg_settings.model_id, fg_settings.device_pref, fg_settings.torch_dtype,
    )
    return EmbeddingService(fg_settings)


def _process_batch(
    rows: list[dict],
    service: EmbeddingService,
    settings: Settings,
) -> tuple[list[dict], int]:
    """Returns (upsert_payload, fail_count)."""
    images: list[Image.Image] = []
    keep_rows: list[dict] = []
    fail = 0
    for row in rows:
        url = row["url"]
        raw = _download(url, settings)
        _polite_sleep(settings)
        if raw is None:
            fail += 1
            continue
        try:
            images.append(_preprocess_image(raw))
            keep_rows.append(row)
        except Exception as exc:  # noqa: BLE001
            logger.warning("preprocess_failed | id=%s exc=%s", row.get("clipart_id"), exc)
            fail += 1

    if not images:
        return [], fail

    vectors = service.embed_images(images=images, normalize=True)
    payload = []
    for row, vec in zip(keep_rows, vectors):
        payload.append({
            "clipart_id": int(row["clipart_id"]),
            "embedding": vec,
            "store": settings.store_name,
            "category": row.get("clipart_category_name", "") or "",
            "clipart_name": row.get("clipart_name", "") or "",
            "url": row.get("url", "") or "",
        })
    return payload, fail


def main() -> int:
    parser = argparse.ArgumentParser(description="Index cliparts into Milvus.")
    parser.add_argument("--csv", default=None, help="Path to product.csv (default from env).")
    parser.add_argument("--rebuild", action="store_true", help="Drop and recreate the collection.")
    parser.add_argument("--limit", type=int, default=None, help="Process at most N rows (smoke test).")
    parser.add_argument("--batch-size", type=int, default=None, help="Override BATCH_SIZE.")
    args = parser.parse_args()

    _setup_logging()
    settings = Settings()
    csv_path = Path(args.csv).resolve() if args.csv else settings.csv_abs_path
    batch_size = args.batch_size or settings.batch_size

    logger.info("config | csv=%s batch=%s rebuild=%s limit=%s", csv_path, batch_size, args.rebuild, args.limit)

    connect(settings)
    coll = ensure_collection(settings, rebuild=args.rebuild)

    rows = _read_csv(csv_path, args.limit)
    logger.info("loaded_csv | rows=%s", len(rows))

    if not args.rebuild:
        existing = query_existing_ids(coll)
        before = len(rows)
        rows = [r for r in rows if int(r["clipart_id"]) not in existing]
        logger.info("idempotent_skip | already=%s todo=%s", before - len(rows), len(rows))

    if not rows:
        logger.info("nothing_to_do")
        return 0

    service = _build_embedding_service()

    embedded = 0
    failed = 0
    for i in range(0, len(rows), batch_size):
        batch = rows[i : i + batch_size]
        payload, batch_fail = _process_batch(batch, service, settings)
        upserted = upsert_rows(coll, payload)
        embedded += upserted
        failed += batch_fail
        logger.info("batch_done | start=%s size=%s embedded=%s failed=%s", i, len(batch), upserted, batch_fail)

    coll.flush()
    logger.info("complete | embedded=%s failed=%s total_in_collection=%s", embedded, failed, coll.num_entities)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 2: Verify import-only (no GPU yet)**

Run:

```bash
cd /home/anhnt2112/Documents/simple_search_tib/script
.venv/bin/python -c "import index; print('import OK')"
```

Expected: `import OK`. (No model load happens at import.)

- [ ] **Step 3: Commit**

```bash
git add script/index.py
git commit -m "script: index.py CLI (download/preprocess/embed/upsert with throttle)"
```

---

## Task 8: Indexing smoke run (50 rows)

**Files:** none (manual verification step).

- [ ] **Step 1: Copy env file**

```bash
cd /home/anhnt2112/Documents/simple_search_tib/script
cp .env.example .env
```

- [ ] **Step 2: Confirm Milvus is up**

```bash
docker compose ps milvus
```

Expected: `tib-milvus` `Up (healthy)`.

- [ ] **Step 3: Run with --limit 50 --rebuild**

```bash
cd /home/anhnt2112/Documents/simple_search_tib/script
.venv/bin/python index.py --csv ../product.csv --limit 50 --rebuild
```

Expected (final lines):

```
INFO index complete | embedded=~50 failed=<small> total_in_collection=~50
```

A few `failed` is acceptable (CDN occasional 4xx). If `embedded == 0`, investigate.

- [ ] **Step 4: Verify in Milvus**

```bash
.venv/bin/python -c "
from settings import Settings
from milvus_client import connect, ensure_collection
s = Settings()
connect(s)
coll = ensure_collection(s, rebuild=False)
print('num_entities:', coll.num_entities)
sample = coll.query(expr='clipart_id >= 0', output_fields=['clipart_id', 'category', 'clipart_name'], limit=3)
for r in sample:
    print(r)
"
```

Expected: `num_entities` near 50; sample rows printed with fields populated.

- [ ] **Step 5: (No commit — runtime data only)**

---

## Task 9: `ui/search/kneedle.py` with TDD

**Files:**
- Create: `ui/search/kneedle.py`
- Modify: `ui/search/tests.py`
- Modify: `ui/requirements.txt`

- [ ] **Step 1: Add `kneed` to `ui/requirements.txt`**

Replace the file with:

```
asgiref==3.11.1
Django==6.0.5
sqlparse==0.5.5
pymilvus>=2.4,<3
httpx>=0.28
kneed>=0.8
```

Install into `ui/.venv`:

```bash
cd /home/anhnt2112/Documents/simple_search_tib/ui
.venv/bin/pip install -r requirements.txt
```

- [ ] **Step 2: Replace `ui/search/tests.py` with kneedle tests**

```python
"""Search-app unit tests."""
from __future__ import annotations

from django.test import TestCase

from search.kneedle import cut


class KneedleCutTests(TestCase):
    def test_empty_list_returns_zero_and_none(self):
        self.assertEqual(cut([]), (0, None))

    def test_short_list_keeps_all(self):
        scores = [0.9, 0.85, 0.8, 0.75, 0.7]
        self.assertEqual(cut(scores), (5, None))

    def test_clear_elbow_truncates(self):
        # 5 high-score then 95 low-score → elbow around index 5
        scores = [0.9] * 5 + [0.2] * 95
        cut_at, elbow = cut(scores)
        self.assertGreaterEqual(cut_at, 1)
        self.assertLessEqual(cut_at, 10)
        self.assertIsNotNone(elbow)

    def test_linear_curve_keeps_all_or_trims(self):
        # Strict linear → kneed may return None or a position; either way the
        # function must return a valid (cut, elbow) without raising.
        scores = [1.0 - i * 0.01 for i in range(50)]
        cut_at, elbow = cut(scores)
        self.assertGreaterEqual(cut_at, 1)
        self.assertLessEqual(cut_at, 50)
```

- [ ] **Step 3: Run tests to verify they fail**

```bash
cd /home/anhnt2112/Documents/simple_search_tib/ui
.venv/bin/python manage.py test search.tests.KneedleCutTests -v 2
```

Expected: ImportError or ModuleNotFoundError on `search.kneedle`.

- [ ] **Step 4: Implement `ui/search/kneedle.py`**

```python
"""Kneedle elbow detection for cutting a sorted-descending score list."""
from __future__ import annotations

from kneed import KneeLocator

_MIN_FOR_KNEE = 20


def cut(scores: list[float]) -> tuple[int, float | None]:
    """Find the elbow on a descending score curve and return (cut_index, score_at_elbow).

    cut_index is exclusive end of slice, i.e. items[:cut_index] is the kept slice.
    Returns (n, None) when the input is too short or the elbow is degenerate.
    """
    n = len(scores)
    if n < _MIN_FOR_KNEE:
        return n, None
    kl = KneeLocator(
        x=range(n),
        y=scores,
        curve="convex",
        direction="decreasing",
        S=1.0,
    )
    knee = kl.knee
    if knee is None or knee <= 0:
        return n, None
    return knee, scores[knee]
```

- [ ] **Step 5: Run tests to verify they pass**

```bash
cd /home/anhnt2112/Documents/simple_search_tib/ui
.venv/bin/python manage.py test search.tests.KneedleCutTests -v 2
```

Expected: 4 tests pass.

- [ ] **Step 6: Commit**

```bash
git add ui/requirements.txt ui/search/kneedle.py ui/search/tests.py
git commit -m "ui: add kneedle elbow-cut helper with unit tests"
```

---

## Task 10: `ui/search/embed_client.py` (HTTP client to fg-clip-2)

**Files:**
- Create: `ui/search/embed_client.py`
- Modify: `ui/search/tests.py` (append)

- [ ] **Step 1: Write failing tests**

Append to `ui/search/tests.py`:

```python
from unittest.mock import patch, MagicMock

from search.embed_client import embed_text, EmbedError


class EmbedClientTests(TestCase):
    @patch("search.embed_client.httpx.post")
    def test_embed_text_returns_vector(self, mock_post):
        mock_response = MagicMock()
        mock_response.json.return_value = {"embeddings": [[0.1, 0.2, 0.3]]}
        mock_response.raise_for_status.return_value = None
        mock_post.return_value = mock_response
        vec = embed_text("hello")
        self.assertEqual(vec, [0.1, 0.2, 0.3])

    @patch("search.embed_client.httpx.post")
    def test_embed_text_raises_embed_error_on_http_failure(self, mock_post):
        import httpx
        mock_post.side_effect = httpx.RequestError("boom", request=MagicMock())
        with self.assertRaises(EmbedError):
            embed_text("hello")
```

- [ ] **Step 2: Run tests, verify they fail**

```bash
cd /home/anhnt2112/Documents/simple_search_tib/ui
.venv/bin/python manage.py test search.tests.EmbedClientTests -v 2
```

Expected: ImportError on `search.embed_client`.

- [ ] **Step 3: Implement `ui/search/embed_client.py`**

```python
"""Thin HTTP client for fg-clip-2's /embeddings/text endpoint."""
from __future__ import annotations

import logging

import httpx
from django.conf import settings

logger = logging.getLogger(__name__)


class EmbedError(RuntimeError):
    """Raised when the fg-clip-2 service is unreachable or returns an error."""


def embed_text(text: str, walk_type: str = "short") -> list[float]:
    url = f"{settings.FGCLIP_URL.rstrip('/')}/embeddings/text"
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
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
cd /home/anhnt2112/Documents/simple_search_tib/ui
.venv/bin/python manage.py test search.tests.EmbedClientTests -v 2
```

Expected: 2 tests pass.

- [ ] **Step 5: Commit**

```bash
git add ui/search/embed_client.py ui/search/tests.py
git commit -m "ui: embed_client (httpx → fg-clip-2 /embeddings/text)"
```

---

## Task 11: `ui/search/milvus_client.py` + `apps.py` connect on startup

**Files:**
- Create: `ui/search/milvus_client.py`
- Modify: `ui/search/apps.py`

- [ ] **Step 1: Implement `ui/search/milvus_client.py`**

```python
"""Singleton-style Milvus access for the Django UI.

`init()` is called from SearchConfig.ready() once per process. `get_collection()`
returns the loaded Collection. `list_categories()` is cached (5 min TTL).
"""
from __future__ import annotations

import logging
import time

from django.conf import settings
from pymilvus import Collection, connections

logger = logging.getLogger(__name__)

_collection: Collection | None = None
_categories_cache: dict = {"data": None, "ts": 0.0}
_CATEGORIES_TTL_SEC = 300


def init() -> None:
    global _collection
    if _collection is not None:
        return
    connections.connect(
        alias="default",
        host=settings.MILVUS_HOST,
        port=str(settings.MILVUS_PORT),
    )
    _collection = Collection(settings.MILVUS_COLLECTION)
    _collection.load()
    logger.info(
        "milvus_init | host=%s port=%s collection=%s",
        settings.MILVUS_HOST, settings.MILVUS_PORT, settings.MILVUS_COLLECTION,
    )


def get_collection() -> Collection:
    if _collection is None:
        raise RuntimeError("milvus not initialized — SearchConfig.ready() must run first")
    return _collection


def list_categories(store: str = "Sample User") -> list[str]:
    now = time.time()
    if _categories_cache["data"] is not None and now - _categories_cache["ts"] < _CATEGORIES_TTL_SEC:
        return _categories_cache["data"]
    coll = get_collection()
    rows = coll.query(
        expr=f'store == "{store}"',
        output_fields=["category"],
        limit=16384,
    )
    cats = sorted({r["category"] for r in rows if r.get("category")})
    _categories_cache["data"] = cats
    _categories_cache["ts"] = now
    return cats
```

- [ ] **Step 2: Update `ui/search/apps.py`**

Replace the existing file (`ui/search/apps.py`) with:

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
```

- [ ] **Step 3: Sanity-check Django app loads**

(Milvus must be up.)

```bash
cd /home/anhnt2112/Documents/simple_search_tib/ui
MILVUS_HOST=localhost MILVUS_PORT=19530 MILVUS_COLLECTION=cliparts \
  .venv/bin/python manage.py check
```

Expected: `System check identified no issues (0 silenced).`

- [ ] **Step 4: Commit**

```bash
git add ui/search/milvus_client.py ui/search/apps.py
git commit -m "ui: milvus_client + AppConfig.ready connect"
```

---

## Task 12: Django settings — env-driven Milvus + FGCLIP_URL

**Files:**
- Modify: `ui/tib/settings.py`

- [ ] **Step 1: Add env-driven settings**

Append to `ui/tib/settings.py` (end of file):

```python

# --- Image-search service wiring ----------------------------------------------
import os as _os

MILVUS_HOST       = _os.getenv("MILVUS_HOST", "localhost")
MILVUS_PORT       = int(_os.getenv("MILVUS_PORT", "19530"))
MILVUS_COLLECTION = _os.getenv("MILVUS_COLLECTION", "cliparts")
FGCLIP_URL        = _os.getenv("FGCLIP_URL", "http://localhost:8000")
SEARCH_TOP_K      = int(_os.getenv("SEARCH_TOP_K", "1000"))
SEARCH_EF         = int(_os.getenv("SEARCH_EF", "256"))

# Override DEBUG/ALLOWED_HOSTS from env when running in container
if _os.getenv("DJANGO_DEBUG", "").lower() in ("0", "false", "no"):
    DEBUG = False
_allowed = _os.getenv("DJANGO_ALLOWED_HOSTS", "")
if _allowed:
    ALLOWED_HOSTS = [h.strip() for h in _allowed.split(",") if h.strip()]
```

- [ ] **Step 2: Verify**

```bash
cd /home/anhnt2112/Documents/simple_search_tib/ui
.venv/bin/python -c "
import os
os.environ['DJANGO_SETTINGS_MODULE'] = 'tib.settings'
os.environ['MILVUS_HOST'] = 'milvus'
os.environ['FGCLIP_URL'] = 'http://fg-clip-2:8000'
import django; django.setup()
from django.conf import settings
print('MILVUS_HOST:', settings.MILVUS_HOST)
print('FGCLIP_URL:', settings.FGCLIP_URL)
print('SEARCH_TOP_K:', settings.SEARCH_TOP_K)
"
```

Expected: prints the env-overridden values.

- [ ] **Step 3: Commit**

```bash
git add ui/tib/settings.py
git commit -m "ui: env-driven Milvus + FGCLIP settings"
```

---

## Task 13: Views + URLs (filter_api, search_api) with view tests

**Files:**
- Modify: `ui/search/views.py`
- Modify: `ui/search/urls.py`
- Modify: `ui/search/tests.py` (append view tests)
- Delete: `ui/search/mock_data.py`

- [ ] **Step 1: Replace `ui/search/views.py`**

```python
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
```

- [ ] **Step 2: Replace `ui/search/urls.py`**

```python
from django.urls import path

from .views import filter_api, search, search_api

urlpatterns = [
    path("", search, name="search"),
    path("api/filters/", filter_api, name="filter_api"),
    path("api/search/", search_api, name="search_api"),
]
```

- [ ] **Step 3: Delete `ui/search/mock_data.py`**

```bash
git rm ui/search/mock_data.py
```

- [ ] **Step 4: Append view tests to `ui/search/tests.py`**

```python
from unittest.mock import MagicMock, patch

from django.test import Client


class FilterApiTests(TestCase):
    @patch("search.views.milvus_client")
    def test_filter_api_returns_stores_and_categories(self, mock_mc):
        mock_mc.list_categories.return_value = ["weiß", "bester papa ever"]
        resp = Client().get("/api/filters/")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["stores"], ["Sample User"])
        self.assertIn("weiß", body["categories"])

    @patch("search.views.milvus_client")
    def test_filter_api_503_on_milvus_failure(self, mock_mc):
        mock_mc.list_categories.side_effect = RuntimeError("down")
        resp = Client().get("/api/filters/")
        self.assertEqual(resp.status_code, 503)


class SearchApiTests(TestCase):
    def _fake_hits(self, scores):
        hits = []
        for i, s in enumerate(scores):
            h = MagicMock()
            h.distance = s
            h.entity.get = lambda key, _i=i: {
                "clipart_id": _i,
                "clipart_name": f"name {_i}",
                "url": f"https://x/{_i}.png",
                "category": "weiß",
            }[key]
            hits.append(h)
        return [hits]

    def test_empty_q_returns_400(self):
        resp = Client().get("/api/search/", {"q": ""})
        self.assertEqual(resp.status_code, 400)

    @patch("search.views.embed_text", return_value=[0.0] * 768)
    @patch("search.views.milvus_client")
    def test_search_api_happy_path(self, mock_mc, _mock_embed):
        scores = [0.9 - 0.001 * i for i in range(50)]
        mock_mc.get_collection.return_value.search.return_value = self._fake_hits(scores)
        resp = Client().get("/api/search/", {"q": "best dad"})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["total"], 50)
        self.assertGreater(len(body["items"]), 0)
        self.assertLessEqual(body["cut_at"], 50)

    @patch("search.views.embed_text")
    @patch("search.views.milvus_client")
    def test_search_api_503_when_embed_fails(self, _mc, mock_embed):
        from search.embed_client import EmbedError
        mock_embed.side_effect = EmbedError("boom")
        resp = Client().get("/api/search/", {"q": "test"})
        self.assertEqual(resp.status_code, 503)
```

- [ ] **Step 5: Run all search-app tests**

```bash
cd /home/anhnt2112/Documents/simple_search_tib/ui
MILVUS_HOST=localhost MILVUS_PORT=19530 \
  .venv/bin/python manage.py test search -v 2
```

Expected: all tests pass (kneedle 4 + embed_client 2 + filter 2 + search 3 = 11).

- [ ] **Step 6: Commit**

```bash
git add ui/search/views.py ui/search/urls.py ui/search/tests.py
git rm ui/search/mock_data.py
git commit -m "ui: search/filter API backed by Milvus + fg-clip-2 + kneedle"
```

---

## Task 14: Rewrite `ui/search/templates/search/index.html`

**Files:**
- Modify: `ui/search/templates/search/index.html` (full rewrite)

- [ ] **Step 1: Replace the template wholesale**

```html
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Image Search by Text</title>
  <style>
    * { margin: 0; padding: 0; box-sizing: border-box; }
    body { font-family: Arial, sans-serif; background: #f5f5f5; min-height: 100vh; }
    header { background: white; border-bottom: 1px solid #ddd; padding: 16px; }
    .row { display: flex; gap: 12px; align-items: center; flex-wrap: wrap; }
    .row + .row { margin-top: 12px; }
    input[type=text] { flex: 1; padding: 10px 12px; font-size: 16px; border: 1px solid #ccc; border-radius: 4px; }
    button { padding: 10px 18px; font-size: 16px; cursor: pointer; border: none; border-radius: 4px; background: #1976d2; color: white; }
    button:disabled { background: #999; cursor: not-allowed; }
    select[disabled] { color: #444; background: #eee; padding: 8px; border: 1px solid #ccc; border-radius: 4px; }
    .chip-row { display: flex; flex-wrap: wrap; gap: 6px; max-height: 90px; overflow-y: auto; padding: 4px; border: 1px solid #ddd; border-radius: 4px; }
    .chip { padding: 4px 10px; font-size: 13px; background: #eee; border-radius: 12px; cursor: pointer; user-select: none; }
    .chip.active { background: #1976d2; color: white; }
    .status { padding: 8px 16px; font-size: 13px; color: #555; background: #fafafa; border-bottom: 1px solid #eee; }
    .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(200px, 1fr)); gap: 12px; padding: 16px; }
    .tile {
      position: relative;
      aspect-ratio: 1 / 1;
      background-color: #7f7f7f;
      background-image:
        linear-gradient(45deg, #888 25%, transparent 25%),
        linear-gradient(-45deg, #888 25%, transparent 25%),
        linear-gradient(45deg, transparent 75%, #888 75%),
        linear-gradient(-45deg, transparent 75%, #888 75%);
      background-size: 20px 20px;
      background-position: 0 0, 0 10px, 10px -10px, 10px 0;
      border-radius: 6px;
      overflow: hidden;
      display: flex;
      flex-direction: column;
    }
    .tile img { width: 100%; height: 100%; object-fit: contain; display: block; }
    .tile .meta {
      position: absolute; bottom: 0; left: 0; right: 0;
      background: rgba(0,0,0,0.55); color: white; font-size: 11px;
      padding: 4px 6px; line-height: 1.2;
      display: flex; justify-content: space-between; gap: 6px;
    }
    .tile .meta .name { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    .tile .meta .score { font-variant-numeric: tabular-nums; }
    .empty { padding: 32px; text-align: center; color: #888; }
  </style>
</head>
<body>
  <header>
    <div class="row">
      <input id="q" type="text" placeholder="Search images by text..." autofocus />
      <button id="searchBtn">Search</button>
    </div>
    <div class="row">
      <label style="font-size:13px;">Store:</label>
      <select id="store" disabled><option>Sample User</option></select>
      <label style="font-size:13px;">Categories:</label>
      <div id="categoryChips" class="chip-row" style="flex:1;">Loading…</div>
    </div>
  </header>
  <div id="status" class="status">Type a query and press Search.</div>
  <div id="grid" class="grid"></div>

  <script>
    const $q = document.getElementById('q');
    const $btn = document.getElementById('searchBtn');
    const $chips = document.getElementById('categoryChips');
    const $status = document.getElementById('status');
    const $grid = document.getElementById('grid');

    const selected = new Set();

    async function loadFilters() {
      try {
        const r = await fetch('/api/filters/');
        if (!r.ok) throw new Error(`filters HTTP ${r.status}`);
        const data = await r.json();
        $chips.innerHTML = '';
        data.categories.forEach(cat => {
          const c = document.createElement('span');
          c.className = 'chip';
          c.textContent = cat;
          c.onclick = () => {
            if (selected.has(cat)) { selected.delete(cat); c.classList.remove('active'); }
            else { selected.add(cat); c.classList.add('active'); }
          };
          $chips.appendChild(c);
        });
      } catch (e) {
        $chips.innerHTML = '<span style="color:#c00">Failed to load categories.</span>';
      }
    }

    function buildSearchUrl(q) {
      const u = new URL('/api/search/', window.location.origin);
      u.searchParams.set('q', q);
      selected.forEach(c => u.searchParams.append('categories[]', c));
      return u.toString();
    }

    function renderResults(body) {
      $grid.innerHTML = '';
      if (!body.items.length) {
        $grid.innerHTML = '<div class="empty">No results.</div>';
      } else {
        body.items.forEach(it => {
          const tile = document.createElement('div');
          tile.className = 'tile';
          const img = document.createElement('img');
          img.src = it.image_url;
          img.alt = it.title;
          img.loading = 'lazy';
          tile.appendChild(img);
          const meta = document.createElement('div');
          meta.className = 'meta';
          meta.innerHTML = `<span class="name" title="${it.title}">${it.title}</span><span class="score">${it.score.toFixed(3)}</span>`;
          tile.appendChild(meta);
          $grid.appendChild(tile);
        });
      }
      const elbow = body.elbow_score == null ? '—' : body.elbow_score.toFixed(3);
      $status.textContent = `${body.items.length} shown · cut@${body.cut_at}/${body.total} · elbow=${elbow}`;
    }

    async function runSearch() {
      const q = $q.value.trim();
      if (!q) { $status.textContent = 'Enter a query.'; $grid.innerHTML = ''; return; }
      $btn.disabled = true;
      $status.textContent = 'Searching…';
      try {
        const r = await fetch(buildSearchUrl(q));
        if (!r.ok) {
          const detail = (await r.json().catch(() => ({}))).detail || `HTTP ${r.status}`;
          $status.textContent = `Error: ${detail}`;
          $grid.innerHTML = '';
        } else {
          renderResults(await r.json());
        }
      } catch (e) {
        $status.textContent = `Network error: ${e.message}`;
      } finally {
        $btn.disabled = false;
      }
    }

    $btn.onclick = runSearch;
    $q.addEventListener('keydown', e => { if (e.key === 'Enter') runSearch(); });
    loadFilters();
  </script>
</body>
</html>
```

- [ ] **Step 2: Manual smoke (with infra + fg-clip-2 not yet up — just template renders)**

Skip browser test until Task 17 (full stack). Now only verify Django sees the template:

```bash
cd /home/anhnt2112/Documents/simple_search_tib/ui
.venv/bin/python -c "
import os
os.environ['DJANGO_SETTINGS_MODULE'] = 'tib.settings'
import django; django.setup()
from django.template.loader import get_template
print('template loaded:', get_template('search/index.html').origin.name)
"
```

Expected: prints the absolute path to the template.

- [ ] **Step 3: Commit**

```bash
git add ui/search/templates/search/index.html
git commit -m "ui: rewrite template with search box, category chips, gray-bg tiles"
```

---

## Task 15: `ui/Dockerfile`

**Files:**
- Create: `ui/Dockerfile`
- Create: `ui/.dockerignore`

- [ ] **Step 1: Write `ui/Dockerfile`**

```dockerfile
FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade pip && pip install -r /app/requirements.txt

COPY manage.py /app/manage.py
COPY tib /app/tib
COPY search /app/search

EXPOSE 8000

CMD ["python", "manage.py", "runserver", "0.0.0.0:8000"]
```

- [ ] **Step 2: Write `ui/.dockerignore`**

```
.venv/
__pycache__/
*.pyc
db.sqlite3
.env
```

- [ ] **Step 3: Test build**

```bash
docker build -t tib-ui:test ui/
```

Expected: build succeeds.

- [ ] **Step 4: Commit**

```bash
git add ui/Dockerfile ui/.dockerignore
git commit -m "ui: Dockerfile (python:3.12-slim, runserver)"
```

---

## Task 16: Add `fg-clip-2` and `ui` to root compose

**Files:**
- Modify: `docker-compose.yml` (append two services)

- [ ] **Step 1: Append `fg-clip-2` and `ui` services**

In `docker-compose.yml`, add these two services under `services:` (above the `volumes:` block):

```yaml
  fg-clip-2:
    build:
      context: ./fg-clip-2
      dockerfile: Dockerfile.gpu
    container_name: tib-fg-clip-2
    env_file:
      - ./fg-clip-2/.env.example
    environment:
      DEVICE_PREF: cuda
      TORCH_DTYPE: float16
      PYTORCH_NVML_BASED_CUDA_CHECK: "1"
    volumes:
      - hf_cache:/root/.cache/huggingface
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
    healthcheck:
      test: ["CMD", "python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8000/docs', timeout=5)"]
      interval: 30s
      start_period: 120s
      timeout: 10s
      retries: 5
    networks: [tib-net]

  ui:
    build:
      context: ./ui
      dockerfile: Dockerfile
    container_name: tib-ui
    environment:
      MILVUS_HOST: milvus
      MILVUS_PORT: "19530"
      MILVUS_COLLECTION: ${MILVUS_COLLECTION:-cliparts}
      FGCLIP_URL: http://fg-clip-2:8000
      DJANGO_DEBUG: "False"
      DJANGO_ALLOWED_HOSTS: "*"
    depends_on:
      milvus:
        condition: service_healthy
      fg-clip-2:
        condition: service_healthy
    ports:
      - "${UI_HOST_PORT:-8080}:8000"
    networks: [tib-net]
```

And update the `volumes:` block to add `hf_cache`:

```yaml
volumes:
  etcd_data: {}
  minio_data: {}
  milvus_data: {}
  hf_cache: {}
```

- [ ] **Step 2: Validate compose**

```bash
cd /home/anhnt2112/Documents/simple_search_tib
cp .env.example .env  # if not yet
docker compose config > /dev/null && echo OK
```

Expected: `OK`.

- [ ] **Step 3: Commit**

```bash
git add docker-compose.yml
git commit -m "infra: add fg-clip-2 (GPU) + ui services to compose"
```

---

## Task 17: Full-stack E2E smoke test

**Files:** none (verification step).

- [ ] **Step 1: Bring up the full stack**

```bash
cd /home/anhnt2112/Documents/simple_search_tib
docker compose up -d
```

- [ ] **Step 2: Wait for fg-clip-2 healthy (model download takes time on first run)**

```bash
for i in $(seq 1 60); do
  status=$(docker inspect --format '{{.State.Health.Status}}' tib-fg-clip-2 2>/dev/null || echo "starting")
  echo "[$i] fg-clip-2 health: $status"
  [ "$status" = "healthy" ] && break
  sleep 10
done
```

Expected: reaches `healthy` (may take 5–10 min on first run for HF download).

- [ ] **Step 3: Confirm UI responds**

```bash
curl -s -o /dev/null -w "%{http_code}\n" http://localhost:8080/
```

Expected: `200`.

- [ ] **Step 4: Confirm filters API**

```bash
curl -s http://localhost:8080/api/filters/ | head -c 200
```

Expected: JSON with `stores` and `categories` keys. (`categories` may be `[]` if Task 8 only indexed 50 — that's fine for smoke.)

- [ ] **Step 5: Confirm search API end-to-end**

```bash
curl -s 'http://localhost:8080/api/search/?q=best%20dad' | python3 -m json.tool | head -30
```

Expected: JSON with `items`, `total`, `cut_at`, `elbow_score`. If `total=0`, indexing didn't run yet — go back to Task 8 with `--limit 200` for a more realistic dataset.

- [ ] **Step 6: Browser smoke**

Open `http://localhost:8080/` in a browser. Type a query (e.g., "best dad") and press Search. Expected:
- Status line shows `N shown · cut@K/<=1000 · elbow=<float>`.
- Image grid populates with cliparts on a gray-checkerboard background.
- Selecting a category chip then re-searching narrows results.

- [ ] **Step 7: Run the full index (optional, ~30–60 min)**

```bash
cd /home/anhnt2112/Documents/simple_search_tib/script
.venv/bin/python index.py --csv ../product.csv
```

Re-running is idempotent — already-embedded `clipart_id`s are skipped.

- [ ] **Step 8: Final commit**

```bash
cd /home/anhnt2112/Documents/simple_search_tib
git add docs/superpowers/
git commit -m "docs: design spec + implementation plan"
```

---

## Self-review notes

This plan covers all 11 sections of the spec:
- §3 schema → Task 6 (`script/milvus_client._build_schema`)
- §4 indexing → Tasks 4–8
- §5 search pipeline → Tasks 9–13
- §6 UI template → Task 14
- §7 file layout → distributed across tasks; matches spec
- §8 compose → Tasks 2 + 16
- §9 operator workflow → Task 17
- §10 testing → tests in Tasks 5, 9, 10, 13
- §11 out-of-scope → respected (no auth, no pagination, no upload-by-image)

No placeholders. Function/property names are stable across tasks (`detect_needs_bg_replace`, `composite_over_gray`, `cut`, `embed_text`, `EmbedError`, `init`, `get_collection`, `list_categories`, `_build_schema`).
