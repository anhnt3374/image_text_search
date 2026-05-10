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
