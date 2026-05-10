# Rerank component (cluster-knee + MMR) — design

**Date**: 2026-05-11
**Service**: `ui/` (Django)
**Status**: approved, ready for implementation plan

## Goal

Add a pluggable rerank step between Milvus search and the API response. Ship two methods in the first pass:

1. **`cluster`** — group similar images, drop low-mean clusters via kneedle, return reordered items.
2. **`mmr`** — Maximal Marginal Relevance: greedy diversity-aware reorder.

Default method is **`none`** (no rerank, current behavior preserved). Method is selectable per-request from the UI cheat menu.

Plus a UI tweak: replace the checkered tile background with a flat gray for easier visibility of low-contrast details.

## Non-goals

- Cross-encoder rerank (separate model service) — out of scope, future method slot.
- Side-by-side A/B compare UI — out of scope.
- Persisting cheat-menu state across reloads.
- Tuning per-dataset — `CLUSTER_COSINE_THRESHOLD` and `lambda` defaults are starting points, exposed via env / UI for runtime tuning.

## Architecture

### New module: `ui/search/rerank.py`

Pure functions, no Django/Milvus imports. Inputs are POD lists/numpy arrays, outputs are reordered lists. Easy to unit-test.

```
RERANK_METHODS = {"none", "cluster", "mmr"}

def cluster_rerank(items, vectors, scores, threshold=0.85): -> (items, scores)
def mmr_rerank(items, vectors, scores, lam=0.7):           -> (items, scores)
```

- `items`: `list[dict]` already hydrated from Milvus hits.
- `vectors`: `np.ndarray` shape `(N, D)` — the same embedding vectors that produced `scores`.
- `scores`: `list[float]` — IP/cosine distance from Milvus, parallel to `items`.

`cluster_rerank` algorithm:

1. Normalize `vectors` row-wise → unit length.
2. Compute pairwise cosine `S = V @ V.T`.
3. Greedy single-linkage: iterate items in score-desc order. For each item, assign to the first existing cluster where any member has `S[i, m] >= threshold`; otherwise start a new cluster.
4. For each cluster, `cluster_mean = mean(scores)`. Sort clusters by `cluster_mean` desc.
5. Apply `kneedle.cut(sorted_means)` to determine `keep_n`. Drop clusters past `keep_n`.
6. Within each kept cluster, sort items by score desc.
7. Concat kept clusters in cluster-mean order. Return `(reordered_items, reordered_scores)`.

`mmr_rerank` algorithm:

1. Normalize `vectors`.
2. Initialize `selected = []`, `remaining = all_indices`.
3. Pick `argmax(scores)` first; move to `selected`.
4. Loop until `remaining` empty: for each `i` in remaining, compute `mmr_i = lam * scores[i] - (1 - lam) * max(cosine(vectors[i], vectors[selected]))`. Pick `argmax(mmr_i)`; move to `selected`.
5. Return items/scores in `selected` order.

### `ui/search/views.py` changes

- New constants/helpers:
  - `RERANK_DEFAULT = "none"`
  - `MMR_LAMBDA_DEFAULT = 0.7`
  - `_parse_rerank(raw) -> "none" | "cluster" | "mmr"` — fallback to default on invalid.
  - `_parse_lambda(raw) -> float` — clamp to `[0.0, 1.0]`, fallback default on invalid.
- Inside `search_api`:
  - Read `?rerank=` and `?mmr_lambda=` query params.
  - When `rerank in {"cluster", "mmr"}`, request `output_fields = [..., "embedding"]` from Milvus.
  - Hydrate hits into items + parallel `vectors` (np.ndarray) + `scores`.
  - Dispatch to the chosen method (or skip rerank for `none`).
  - For `cluster`: skip the existing item-level kneedle (cluster filter replaces it). Response fields: `total = len(milvus_hits)` (pre-rerank, unchanged semantics), `cut_at = len(reordered_items)` (post-rerank count), `elbow_score = None`.
  - For `mmr`: skip kneedle. MMR drops nothing, so `total = cut_at = len(reordered_items)`. `elbow_score = None`.
  - For `none`: keep existing kneedle behavior unchanged. `total = len(milvus_hits)`, `cut_at = kneedle_index`, `elbow_score = float or None`.
- Response gains a `"rerank": "<method>"` field for debugging.

### `ui/tib/settings.py` changes

```
CLUSTER_COSINE_THRESHOLD = float(_os.getenv("CLUSTER_COSINE_THRESHOLD", "0.85"))
MMR_LAMBDA_DEFAULT       = float(_os.getenv("MMR_LAMBDA_DEFAULT", "0.7"))
```

### UI changes (`search/templates/search/index.html`)

- Cheat menu adds two rows below the existing **Top K**:
  - **Rerank**: `<select>` with `None` (selected default), `Cluster (knee)`, `MMR`.
  - **λ (MMR)**: `<select>` with `0.3 / 0.5 / 0.7 (default) / 0.9`. Disabled when Rerank ≠ MMR.
- `buildSearchUrl()` appends `&rerank=<value>`, and `&mmr_lambda=<value>` only when method is MMR.
- Status bar appends `· rerank=<value>` (and `· λ=<value>` when MMR).
- Tile CSS: replace the four `linear-gradient(...)` checkered layers with `background: #d0d0d0;`. Keep `aspect-ratio`, `border-radius`, `overflow:hidden`. Image `object-fit: contain` is unchanged.

## Data flow

```
[query, filters, top, rerank, mmr_lambda] (URL)
   ↓
embed_text(query) → vec
   ↓
milvus.search(vec, expr, top_k, output_fields)        # +embedding when rerank!=none
   ↓
hydrate hits → (items, vectors, scores)
   ↓
dispatch:
   none    → kneedle.cut(scores) → cut to keep[n]      # current behavior
   cluster → cluster_rerank(items, vectors, scores, threshold)
   mmr     → mmr_rerank(items, vectors, scores, lam)
   ↓
JsonResponse(items, total, cut_at, elbow_score, rerank)
```

## Error handling

- Invalid `rerank` value → fallback to `"none"`. Do not error.
- Invalid `mmr_lambda` → fallback to default `0.7`. Do not error.
- Embedding field missing in any hit (shouldn't happen, defensive) → log warning, fall back to `"none"` for that request.
- Numerical edge cases:
  - `len(items) == 0` → return `(items, scores)` unchanged.
  - `len(items) == 1` → both methods trivially return as-is.
  - All identical vectors → cluster_rerank returns one cluster, no kneedle drop.

## Testing

New test classes in `search/tests.py`:

**`RerankClusterTests`**:
- `test_two_well_separated_clusters_preserved`: 5 vectors at one direction + 5 at orthogonal direction → exactly 2 clusters; output ordered by cluster mean.
- `test_single_cluster_no_drop`: 10 near-identical vectors → 1 cluster; nothing dropped; order = score desc.
- `test_low_mean_cluster_dropped`: 5 high-score vectors clumped + 3 low-score outliers in another cluster → kneedle drops the low cluster.
- `test_empty_input_safe`.

**`RerankMMRTests`**:
- `test_lambda_one_equals_score_order`: `λ=1.0` → output equals `scores` desc order.
- `test_lambda_zero_picks_diverse`: `λ=0.0` after first pick → next pick is the most distant item.
- `test_two_cluster_interleaving`: 2 clusters, `λ=0.5` → first item from cluster A, second from cluster B (interleaved, not blocked).
- `test_empty_input_safe`.

**`SearchApiTests` extensions**:
- `test_search_api_rerank_none_keeps_current_behavior`: default `?rerank=none` → kneedle still applied.
- `test_search_api_rerank_cluster_skips_item_kneedle`: `?rerank=cluster` → response `cut_at == len(items)` and `total >= cut_at`, `elbow_score is None`, `rerank == "cluster"`.
- `test_search_api_invalid_rerank_falls_back`: `?rerank=garbage` → behaves like `none`.
- `test_search_api_invalid_lambda_uses_default`: `?rerank=mmr&mmr_lambda=99` → 200, processes with default λ.

All tests inject mocks via existing `@patch("search.views.milvus_client")` pattern. Pure rerank tests do not need Django at all — plain unittest is fine.

## Compatibility

- Default behavior unchanged for clients that don't send `?rerank=`. The 11 existing tests must continue passing without modification.
- API response gains a new `rerank` field; clients that ignore unknown fields are unaffected.
- No new pip deps. `numpy` already arrives via `pymilvus`.

## Configuration

Environment variables (add to `.env.example` if useful):

| Var | Default | Effect |
|-----|---------|--------|
| `CLUSTER_COSINE_THRESHOLD` | `0.85` | Higher → smaller clusters; lower → fewer, bigger clusters. |
| `MMR_LAMBDA_DEFAULT` | `0.7` | Used when UI does not pass `mmr_lambda`. |

UI-passed `mmr_lambda` always wins over the env default for that request.

## Risk / open questions

- **Threshold sensitivity**: 0.85 cosine threshold for cluster_rerank is a starting point. We will only know the right value by trying queries against the real index and watching the rerank effect. Exposed via env so we don't need a redeploy to tune.
- **Cost of returning embeddings from Milvus**: each hit now carries a 768-float vector. For top_k=2000 that's ~6 MB. Acceptable for an internal tool, but worth watching latency.
- **Greedy single-linkage chains**: a long chain of items each within 0.85 of the previous can collapse into one giant cluster even when the endpoints are far apart. Single-linkage is the simplest pass; if this causes problems in practice, switch to complete-linkage (still pure-numpy, ~5 extra lines).

## Out of scope (followups)

- Cross-encoder rerank method.
- Side-by-side A/B compare in the UI.
- Persisting cheat-menu choices across reloads.
- Showing cluster boundaries visually.
- Per-dataset auto-tuning of threshold / λ.
