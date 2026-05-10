# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository layout

This repo contains two independent services that are not yet wired together:

- `fg-clip-2/` — FastAPI inference service that wraps the `qihoo360/fg-clip2-base` model (loaded via `transformers.AutoModelForCausalLM` with `trust_remote_code=True`) and exposes text + image embedding endpoints.
- `ui/` — Django 6 project (`tib` config, `search` app) that renders a single-page image search UI. **Currently backed by `ui/search/mock_data.py`, not by the embedding service.** Wiring the UI to fg-clip-2 is a future task.

Each service has its own `requirements.txt` and `.venv/`. Treat them as separate Python projects.

## fg-clip-2 service

### Running

```bash
cd fg-clip-2
# Local dev (uses .venv if present)
uvicorn app.main:create_app --factory --host 0.0.0.0 --port 8000

# Docker (CPU / GPU variants)
docker compose -f docker-compose.cpu.yml up --build
docker compose -f docker-compose.gpu.yml up --build
```

### Tests

```bash
cd fg-clip-2
pytest                              # whole suite
pytest tests/test_api.py::test_text_embedding   # single test
```

Tests use FastAPI's `TestClient` with a `FakeEmbeddingService` injected through `create_app(service_factory=...)`. The real model is **never loaded** in tests — when adding tests, follow the same pattern and inject a fake rather than letting `EmbeddingService` instantiate.

### Architecture notes

- `app/main.py:create_app()` is a factory; the real app object is `app/main.py:app`. The `--factory` flag in uvicorn/CMD is required because the entry point is the factory, not a pre-built app.
- `EmbeddingService` is constructed once per process inside the FastAPI `lifespan` and stored on `app.state.embedding_service`. Endpoints retrieve it from there — do not import or instantiate it directly in route handlers.
- All configuration is environment-driven via `app/config.py:Settings` (a plain `@dataclass`, not Pydantic Settings). Add new config knobs there with an `os.getenv(...)` default.
- Output embedding dimension is hard-coded to **768** in `EmbeddingService.output_dimension` because `text_config.projection_size = 768` for this checkpoint. Change here if swapping models.
- Text embedding has two `walk_type` modes — `"short"` (max_length 64) and `"long"` (max_length 196) — that map onto the model's `get_text_features(walk_type=...)` argument. The API only exposes these two; do not invent new values without checking the upstream model.
- Device/dtype selection lives in `EmbeddingService._select_device` / `_select_dtype`. CUDA path uses `torch.float16` + `torch.amp.autocast`; CPU path uses `float32` and a `nullcontext`. Respect this split when adding inference code.

### Known gotchas

- `Dockerfile.cpu` and `Dockerfile.gpu` `COPY requirements-common.txt` and `.env.example`, but **neither file exists in the repo**. Docker builds will fail until those are added or the Dockerfiles are pointed at `requirements.txt`. If the user asks why a build fails, this is the first thing to check.
- `trust_remote_code=True` is required — the FG-CLIP2 repo registers a custom `Fgclip2Model` class. Don't remove this flag.

## ui (Django) service

### Running

```bash
cd ui
python manage.py runserver                       # dev server on :8000 (collides with fg-clip-2 default)
python manage.py migrate                         # apply migrations
python manage.py test                            # run Django tests
python manage.py test search.tests.TestName      # single test
```

### Architecture notes

- The `search` app has **no models** (`search/models.py` is empty) and no real persistence beyond a stock `db.sqlite3`. All data served by `filter_api` and `image_api` comes from `search/mock_data.py`, which generates `IMAGES` at import time from the `STORE_CATEGORIES` dict.
- API endpoints (`ui/search/urls.py`):
  - `GET /api/filters/` → `{stores, store_categories}`
  - `GET /api/images/?page=N&stores[]=...&categories[]=...` → paginated 12-per-page image list filtered by store/category
- The UI is a single template `search/templates/search/index.html` with inline CSS/JS — there is no static assets pipeline.
- `tib/settings.py` is the default `startproject` output: `DEBUG=True`, `SECRET_KEY` checked into source, SQLite. Treat as dev-only; do not assume production hardening.

## Cross-cutting

- Both services default to port **8000**. When running locally together, override one of them (e.g. `--port 8001` for uvicorn or `runserver 8001` for Django).
- There is no top-level orchestration (no root Makefile, no monorepo tooling). Always `cd` into the relevant service before running commands.
- The repo is **not** a git repository. Don't suggest git operations unless the user initializes one first.
