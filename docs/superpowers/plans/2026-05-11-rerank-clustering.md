# Rerank Component (cluster-knee + MMR) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a pluggable rerank step to the search pipeline with two methods (`cluster`, `mmr`), selectable from the cheat menu; default `none` keeps current behavior. Replace the checkered tile background with a flat gray.

**Architecture:** A new pure-function module `ui/search/rerank.py` exposes `cluster_rerank` and `mmr_rerank`. `views.search_api` reads `?rerank=` and `?mmr_lambda=` query params, requests the embedding vector from Milvus when rerank is active, and dispatches to the chosen method. The existing item-level `kneedle.cut` is reused for cluster-level filtering (with a new `min_for_knee` knob to make it usable for short cluster lists).

**Tech Stack:** Python 3.12, Django 6, pymilvus, numpy (already pulled in by pymilvus), `kneed` (already a dep).

**Spec:** `docs/superpowers/specs/2026-05-11-rerank-clustering-design.md`

---

### Task 1: Add settings constants

**Files:**
- Modify: `ui/tib/settings.py`

- [ ] **Step 1: Add the two new env-driven constants below the existing image-search settings**

In `ui/tib/settings.py`, find the block that ends with `SEARCH_EF = int(_os.getenv("SEARCH_EF", "1024"))` and append below it:

```python
CLUSTER_COSINE_THRESHOLD = float(_os.getenv("CLUSTER_COSINE_THRESHOLD", "0.85"))
MMR_LAMBDA_DEFAULT       = float(_os.getenv("MMR_LAMBDA_DEFAULT", "0.7"))
```

- [ ] **Step 2: Verify Django still boots with the new settings**

Run from `ui/`:
```
.venv/bin/python manage.py check
```
Expected: `System check identified no issues (0 silenced).`

- [ ] **Step 3: Commit**

```bash
cd /home/anhnt2112/Documents/simple_search_tib
git add ui/tib/settings.py
git commit -m "settings: add CLUSTER_COSINE_THRESHOLD and MMR_LAMBDA_DEFAULT"
```

---

### Task 2: Extend `kneedle.cut` with `min_for_knee` parameter

**Files:**
- Modify: `ui/search/kneedle.py`
- Modify: `ui/search/tests.py` (add one test in `KneedleCutTests`)

- [ ] **Step 1: Write the failing test**

Append this test to the `KneedleCutTests` class in `ui/search/tests.py` (right after `test_linear_curve_keeps_all_or_trims`):

```python
    def test_min_for_knee_overrides_default(self):
        # 6-element list with a clear elbow at index 2.
        scores = [0.9, 0.85, 0.20, 0.18, 0.15, 0.10]
        # Default min_for_knee=20 → too short, no cut.
        cut_at_default, _ = cut(scores)
        self.assertEqual(cut_at_default, 6)
        # Lowered min_for_knee → kneedle runs and picks an elbow.
        cut_at_low, elbow = cut(scores, min_for_knee=3)
        self.assertGreaterEqual(cut_at_low, 1)
        self.assertLess(cut_at_low, 6)
        self.assertIsNotNone(elbow)
```

- [ ] **Step 2: Run the test to confirm it fails**

Run from `ui/`:
```
.venv/bin/python manage.py test search.tests.KneedleCutTests.test_min_for_knee_overrides_default -v 2
```
Expected: FAIL with `TypeError: cut() got an unexpected keyword argument 'min_for_knee'`.

- [ ] **Step 3: Implement the parameter**

Replace the contents of `ui/search/kneedle.py` with:

```python
"""Kneedle elbow detection for cutting a sorted-descending score list."""
from __future__ import annotations

from kneed import KneeLocator

DEFAULT_MIN_FOR_KNEE = 20


def cut(scores: list[float], min_for_knee: int = DEFAULT_MIN_FOR_KNEE) -> tuple[int, float | None]:
    """Find the elbow on a descending score curve and return (cut_index, score_at_elbow).

    cut_index is exclusive end of slice, i.e. items[:cut_index] is the kept slice.
    Returns (n, None) when len(scores) < min_for_knee or the elbow is degenerate.
    """
    n = len(scores)
    if n < min_for_knee:
        return n, None
    kl = KneeLocator(
        x=range(n),
        y=scores,
        curve="convex",
        direction="decreasing",
        S=1.0,
        online=True,
    )
    knee = kl.knee
    if knee is None or knee <= 0:
        return n, None
    return int(knee), scores[int(knee)]
```

- [ ] **Step 4: Run the test to confirm it passes and the existing kneedle tests still pass**

Run from `ui/`:
```
.venv/bin/python manage.py test search.tests.KneedleCutTests -v 2
```
Expected: 5 tests, all PASS.

- [ ] **Step 5: Commit**

```bash
cd /home/anhnt2112/Documents/simple_search_tib
git add ui/search/kneedle.py ui/search/tests.py
git commit -m "kneedle: add min_for_knee param (default 20, backwards-compatible)"
```

---

### Task 3: `rerank.py` skeleton + `none` no-op + cluster_rerank tests (TDD)

**Files:**
- Create: `ui/search/rerank.py`
- Modify: `ui/search/tests.py` (add `RerankClusterTests`)

- [ ] **Step 1: Write the failing tests**

Append to `ui/search/tests.py` (after the existing test classes; add `import numpy as np` at the top of the file if not present):

```python
import numpy as np

from search.rerank import cluster_rerank


def _unit_vec(direction: list[float]) -> list[float]:
    arr = np.array(direction, dtype=np.float32)
    return (arr / np.linalg.norm(arr)).tolist()


class RerankClusterTests(TestCase):
    def _items(self, n):
        return [{"id": i, "score": None} for i in range(n)]

    def test_empty_input_safe(self):
        items, scores = cluster_rerank([], np.zeros((0, 4), dtype=np.float32), [], threshold=0.85)
        self.assertEqual(items, [])
        self.assertEqual(scores, [])

    def test_single_cluster_no_drop(self):
        # 6 near-identical vectors (cosine ~1.0) — one cluster, kept entirely.
        vecs = np.array([_unit_vec([1.0, 0.01 * i, 0.0, 0.0]) for i in range(6)], dtype=np.float32)
        scores = [0.9 - 0.01 * i for i in range(6)]
        items = self._items(6)
        out_items, out_scores = cluster_rerank(items, vecs, scores, threshold=0.85)
        self.assertEqual(len(out_items), 6)
        # Order is by score desc within the single cluster.
        self.assertEqual([it["id"] for it in out_items], [0, 1, 2, 3, 4, 5])

    def test_two_well_separated_clusters_preserved(self):
        # 4 vectors near +x, 4 vectors near +y. With 2 clusters and default
        # min_for_knee, kneedle keeps both — but the order should be by cluster
        # mean score, with within-cluster items ordered by score desc.
        vecs_a = [_unit_vec([1.0, 0.01 * i, 0.0]) for i in range(4)]   # cluster A
        vecs_b = [_unit_vec([0.0, 1.0, 0.01 * i]) for i in range(4)]   # cluster B
        vecs = np.array(vecs_a + vecs_b, dtype=np.float32)
        # Cluster A mean = 0.85, Cluster B mean = 0.55 → A first.
        scores = [0.9, 0.85, 0.84, 0.81] + [0.6, 0.55, 0.55, 0.50]
        items = self._items(8)
        out_items, _ = cluster_rerank(items, vecs, scores, threshold=0.85)
        self.assertEqual(len(out_items), 8)
        # First 4 should be cluster A (ids 0..3), next 4 cluster B (ids 4..7).
        first_four = {it["id"] for it in out_items[:4]}
        last_four  = {it["id"] for it in out_items[4:]}
        self.assertEqual(first_four, {0, 1, 2, 3})
        self.assertEqual(last_four, {4, 5, 6, 7})

    def test_low_mean_clusters_dropped_with_kneedle(self):
        # Five well-separated clusters of 4 items each, scores chosen so cluster
        # means form a clear elbow: [0.92, 0.88, 0.20, 0.18, 0.15].
        directions = [
            [1, 0, 0, 0, 0],
            [0, 1, 0, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 0, 1, 0],
            [0, 0, 0, 0, 1],
        ]
        vecs = []
        scores = []
        cluster_means_target = [0.92, 0.88, 0.20, 0.18, 0.15]
        for d, m in zip(directions, cluster_means_target):
            for j in range(4):
                vecs.append(_unit_vec([x + 0.001 * j for x in d]))
                scores.append(m)
        vecs = np.array(vecs, dtype=np.float32)
        items = self._items(20)
        out_items, _ = cluster_rerank(items, vecs, scores, threshold=0.85)
        # The two top clusters (8 items) should survive; the rest dropped.
        kept_ids = {it["id"] for it in out_items}
        # Cluster 0 = ids 0..3, cluster 1 = ids 4..7.
        self.assertTrue({0, 1, 2, 3, 4, 5, 6, 7}.issubset(kept_ids))
        self.assertLess(len(out_items), 20)
```

- [ ] **Step 2: Run the tests to confirm they fail**

Run from `ui/`:
```
.venv/bin/python manage.py test search.tests.RerankClusterTests -v 2
```
Expected: ImportError / ModuleNotFoundError for `search.rerank`.

- [ ] **Step 3: Implement `cluster_rerank`**

Create `ui/search/rerank.py`:

```python
"""Pluggable rerank methods for top-K results from Milvus.

All functions are pure: they take (items, vectors, scores) and return a
reordered (items, scores) tuple. No Django/Milvus imports.
"""
from __future__ import annotations

import numpy as np

from .kneedle import cut as kneedle_cut

RERANK_METHODS = ("none", "cluster", "mmr")
CLUSTER_MIN_FOR_KNEE = 5


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return vectors / norms


def cluster_rerank(
    items: list[dict],
    vectors: np.ndarray,
    scores: list[float],
    threshold: float = 0.85,
) -> tuple[list[dict], list[float]]:
    """Greedy single-linkage cluster + kneedle drop on cluster means.

    1. Normalize vectors, compute pairwise cosine.
    2. Walk items in score-desc order. Assign each to the first existing
       cluster where any member has cosine >= threshold; else start a new one.
    3. Sort clusters by mean score desc.
    4. Apply kneedle (with min_for_knee=CLUSTER_MIN_FOR_KNEE) to drop low clusters.
    5. Within each kept cluster, items are kept in score-desc order.
    6. Concatenate kept clusters in order and return (items, scores).
    """
    n = len(items)
    if n == 0:
        return [], []

    V = _normalize(vectors.astype(np.float32))
    sim = V @ V.T  # (N, N) cosine matrix

    order = sorted(range(n), key=lambda i: scores[i], reverse=True)

    clusters: list[list[int]] = []  # each cluster is a list of item indices
    for i in order:
        placed = False
        for cl in clusters:
            if any(sim[i, m] >= threshold for m in cl):
                cl.append(i)
                placed = True
                break
        if not placed:
            clusters.append([i])

    cluster_means = [float(np.mean([scores[m] for m in cl])) for cl in clusters]
    cluster_order = sorted(range(len(clusters)), key=lambda c: cluster_means[c], reverse=True)
    sorted_means = [cluster_means[c] for c in cluster_order]

    keep_n, _ = kneedle_cut(sorted_means, min_for_knee=CLUSTER_MIN_FOR_KNEE)
    kept_cluster_ids = cluster_order[:keep_n]

    out_items: list[dict] = []
    out_scores: list[float] = []
    for c in kept_cluster_ids:
        members_sorted = sorted(clusters[c], key=lambda i: scores[i], reverse=True)
        for i in members_sorted:
            out_items.append(items[i])
            out_scores.append(scores[i])
    return out_items, out_scores
```

- [ ] **Step 4: Run the tests to confirm they pass**

Run from `ui/`:
```
.venv/bin/python manage.py test search.tests.RerankClusterTests -v 2
```
Expected: 4 tests, all PASS.

- [ ] **Step 5: Commit**

```bash
cd /home/anhnt2112/Documents/simple_search_tib
git add ui/search/rerank.py ui/search/tests.py
git commit -m "rerank: add cluster_rerank (single-linkage + kneedle on cluster means)"
```

---

### Task 4: `mmr_rerank`

**Files:**
- Modify: `ui/search/rerank.py`
- Modify: `ui/search/tests.py` (add `RerankMMRTests`)

- [ ] **Step 1: Write the failing tests**

Append to `ui/search/tests.py`:

```python
from search.rerank import mmr_rerank


class RerankMMRTests(TestCase):
    def _items(self, n):
        return [{"id": i} for i in range(n)]

    def test_empty_input_safe(self):
        items, scores = mmr_rerank([], np.zeros((0, 4), dtype=np.float32), [], lam=0.7)
        self.assertEqual(items, [])
        self.assertEqual(scores, [])

    def test_lambda_one_equals_score_order(self):
        vecs = np.array(
            [_unit_vec([1.0, 0.01 * i, 0.0]) for i in range(5)],
            dtype=np.float32,
        )
        scores = [0.5, 0.9, 0.2, 0.7, 0.3]
        items = self._items(5)
        out_items, out_scores = mmr_rerank(items, vecs, scores, lam=1.0)
        self.assertEqual([it["id"] for it in out_items], [1, 3, 0, 4, 2])
        self.assertEqual(out_scores, [0.9, 0.7, 0.5, 0.3, 0.2])

    def test_lambda_zero_picks_diverse(self):
        # First pick is highest-score, after that pure diversity.
        # Vectors: first along +x, then +y, then +x again, then +z.
        # Scores all equal so first pick is index 0 by stability.
        vecs = np.array([
            _unit_vec([1.0, 0.0, 0.0]),  # 0
            _unit_vec([1.0, 0.0, 0.0]),  # 1 (same as 0)
            _unit_vec([0.0, 1.0, 0.0]),  # 2 (orthogonal to 0)
            _unit_vec([0.0, 0.0, 1.0]),  # 3 (orthogonal to 0 and 2)
        ], dtype=np.float32)
        scores = [0.9, 0.8, 0.5, 0.4]
        items = self._items(4)
        out_items, _ = mmr_rerank(items, vecs, scores, lam=0.0)
        # First pick: highest score → id 0.
        self.assertEqual(out_items[0]["id"], 0)
        # Second pick (lam=0 → pure min similarity to selected): id 2 or 3 (cos=0)
        # not id 1 (cos=1).
        self.assertIn(out_items[1]["id"], {2, 3})

    def test_two_cluster_interleaving(self):
        # Two clusters, lambda=0.5 should interleave.
        vecs_a = [_unit_vec([1.0, 0.01 * i, 0.0]) for i in range(3)]
        vecs_b = [_unit_vec([0.0, 1.0, 0.01 * i]) for i in range(3)]
        vecs = np.array(vecs_a + vecs_b, dtype=np.float32)
        scores = [0.9, 0.88, 0.86, 0.85, 0.82, 0.80]
        items = self._items(6)
        out_items, _ = mmr_rerank(items, vecs, scores, lam=0.5)
        # First pick is the highest score in cluster A (id 0).
        self.assertEqual(out_items[0]["id"], 0)
        # Second pick should be from cluster B (ids 3..5), not from A (ids 1..2).
        self.assertIn(out_items[1]["id"], {3, 4, 5})
```

- [ ] **Step 2: Run the tests to confirm they fail**

Run from `ui/`:
```
.venv/bin/python manage.py test search.tests.RerankMMRTests -v 2
```
Expected: ImportError for `mmr_rerank`.

- [ ] **Step 3: Implement `mmr_rerank`**

Append to `ui/search/rerank.py` (below `cluster_rerank`):

```python
def mmr_rerank(
    items: list[dict],
    vectors: np.ndarray,
    scores: list[float],
    lam: float = 0.7,
) -> tuple[list[dict], list[float]]:
    """Maximal Marginal Relevance greedy reorder.

    First pick = argmax(scores). Each subsequent pick maximizes
        lam * score_i - (1 - lam) * max_{j in selected} cosine(v_i, v_j)

    All input items are returned, just reordered. Scores are passed through.
    """
    n = len(items)
    if n == 0:
        return [], []

    V = _normalize(vectors.astype(np.float32))
    sim = V @ V.T

    scores_arr = np.asarray(scores, dtype=np.float32)
    selected: list[int] = []
    remaining = set(range(n))

    first = int(np.argmax(scores_arr))
    selected.append(first)
    remaining.discard(first)

    while remaining:
        # max similarity to any selected item, per remaining index.
        sel_idx = np.array(selected, dtype=np.int64)
        max_sim_to_sel = sim[:, sel_idx].max(axis=1)  # (N,)
        best_i = -1
        best_val = -float("inf")
        for i in remaining:
            mmr = lam * float(scores_arr[i]) - (1.0 - lam) * float(max_sim_to_sel[i])
            if mmr > best_val:
                best_val = mmr
                best_i = i
        selected.append(best_i)
        remaining.discard(best_i)

    out_items = [items[i] for i in selected]
    out_scores = [float(scores_arr[i]) for i in selected]
    return out_items, out_scores
```

- [ ] **Step 4: Run the tests to confirm they pass**

Run from `ui/`:
```
.venv/bin/python manage.py test search.tests.RerankMMRTests -v 2
```
Expected: 4 tests, all PASS.

- [ ] **Step 5: Commit**

```bash
cd /home/anhnt2112/Documents/simple_search_tib
git add ui/search/rerank.py ui/search/tests.py
git commit -m "rerank: add mmr_rerank (greedy MMR with score+diversity tradeoff)"
```

---

### Task 5: Wire `views.search_api` to dispatch reranks

**Files:**
- Modify: `ui/search/views.py`
- Modify: `ui/search/tests.py` (extend `SearchApiTests`)

- [ ] **Step 1: Write the failing tests**

Append to the `SearchApiTests` class in `ui/search/tests.py`:

```python
    def _fake_hits_with_vec(self, scores, vec_dim=4):
        hits = []
        for i, s in enumerate(scores):
            h = MagicMock()
            h.distance = s
            # cycle through orthogonal-ish directions so we get >=2 clusters
            direction = [0.0] * vec_dim
            direction[i % vec_dim] = 1.0
            entity_dict = {
                "clipart_id": i,
                "clipart_name": f"name {i}",
                "url": f"https://x/{i}.png",
                "category": "weiß",
                "embedding": direction,
            }
            h.entity.get = lambda key, _d=entity_dict: _d[key]
            hits.append(h)
        return [hits]

    @patch("search.views.embed_text", return_value=[0.0] * 768)
    @patch("search.views.milvus_client")
    def test_search_api_rerank_none_keeps_kneedle(self, mock_mc, _embed):
        # 100 scores, clear elbow → kneedle should cut.
        scores = [0.9] * 5 + [0.2] * 95
        mock_mc.get_collection.return_value.search.return_value = self._fake_hits(scores)
        resp = Client().get("/api/search/", {"q": "x", "rerank": "none"})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["rerank"], "none")
        self.assertLess(body["cut_at"], 100)  # kneedle cut something
        self.assertEqual(body["total"], 100)

    @patch("search.views.embed_text", return_value=[0.0] * 768)
    @patch("search.views.milvus_client")
    def test_search_api_rerank_cluster_skips_item_kneedle(self, mock_mc, _embed):
        scores = [0.9 - 0.001 * i for i in range(40)]
        mock_mc.get_collection.return_value.search.return_value = self._fake_hits_with_vec(scores)
        resp = Client().get("/api/search/", {"q": "x", "rerank": "cluster"})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["rerank"], "cluster")
        # cluster_rerank reorders within kept clusters; cut_at == len(items),
        # total still reports raw Milvus count.
        self.assertEqual(body["cut_at"], len(body["items"]))
        self.assertGreaterEqual(body["total"], body["cut_at"])
        self.assertIsNone(body["elbow_score"])

    @patch("search.views.embed_text", return_value=[0.0] * 768)
    @patch("search.views.milvus_client")
    def test_search_api_rerank_mmr_returns_all_reordered(self, mock_mc, _embed):
        scores = [0.5 + 0.01 * i for i in range(20)]
        mock_mc.get_collection.return_value.search.return_value = self._fake_hits_with_vec(scores)
        resp = Client().get(
            "/api/search/",
            {"q": "x", "rerank": "mmr", "mmr_lambda": "0.5"},
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["rerank"], "mmr")
        # MMR drops nothing.
        self.assertEqual(len(body["items"]), 20)
        self.assertEqual(body["cut_at"], 20)
        self.assertEqual(body["total"], 20)
        self.assertIsNone(body["elbow_score"])

    @patch("search.views.embed_text", return_value=[0.0] * 768)
    @patch("search.views.milvus_client")
    def test_search_api_invalid_rerank_falls_back_to_none(self, mock_mc, _embed):
        scores = [0.9 - 0.01 * i for i in range(40)]
        mock_mc.get_collection.return_value.search.return_value = self._fake_hits(scores)
        resp = Client().get("/api/search/", {"q": "x", "rerank": "garbage"})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["rerank"], "none")

    @patch("search.views.embed_text", return_value=[0.0] * 768)
    @patch("search.views.milvus_client")
    def test_search_api_invalid_lambda_uses_default(self, mock_mc, _embed):
        scores = [0.9 - 0.01 * i for i in range(20)]
        mock_mc.get_collection.return_value.search.return_value = self._fake_hits_with_vec(scores)
        resp = Client().get(
            "/api/search/",
            {"q": "x", "rerank": "mmr", "mmr_lambda": "99"},  # out of [0,1]
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["rerank"], "mmr")
        self.assertEqual(len(body["items"]), 20)
```

- [ ] **Step 2: Run the tests to confirm they fail**

Run from `ui/`:
```
.venv/bin/python manage.py test search.tests.SearchApiTests -v 2
```
Expected: the 5 new tests fail (e.g. `KeyError: 'rerank'` or `cut_at` mismatch). Existing 3 tests in this class still PASS.

- [ ] **Step 3: Implement the dispatch in `views.py`**

Replace the contents of `ui/search/views.py` with:

```python
"""Search views: HTML index + filter_api + search_api."""
from __future__ import annotations

import json
import logging

import numpy as np
from django.conf import settings
from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.http import require_GET

from . import milvus_client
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

    try:
        vec = embed_text(q)
    except EmbedError:
        return JsonResponse({"detail": "embedding_service_unavailable"}, status=503)

    parts = [f'store == "{STORE_NAME}"']
    if categories:
        parts.append(f"category in {json.dumps(categories, ensure_ascii=False)}")
    expr = " && ".join(parts)

    top_k = _parse_top(request.GET.get("top"), settings.SEARCH_TOP_K)
    ef = max(settings.SEARCH_EF, top_k)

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

    if rerank == "cluster":
        vectors = np.array(
            [list(h.entity.get("embedding") or []) for h in hits],
            dtype=np.float32,
        )
        items, _ = cluster_rerank(
            raw_items, vectors, raw_scores,
            threshold=settings.CLUSTER_COSINE_THRESHOLD,
        )
        cut_at = len(items)
        elbow_score = None
    elif rerank == "mmr":
        vectors = np.array(
            [list(h.entity.get("embedding") or []) for h in hits],
            dtype=np.float32,
        )
        items, _ = mmr_rerank(raw_items, vectors, raw_scores, lam=mmr_lambda)
        cut_at = len(items)
        elbow_score = None
    else:
        cut_at, elbow_score = kneedle_cut(raw_scores)
        items = raw_items[:cut_at]

    # Refresh score field on items in case rerank reordered (it didn't mutate
    # 'score', just reordered dict references — but be explicit).
    return JsonResponse({
        "items": items,
        "total": total,
        "cut_at": cut_at,
        "elbow_score": elbow_score,
        "rerank": rerank,
    })
```

- [ ] **Step 4: Run the full test suite to confirm everything passes**

Run from `ui/`:
```
.venv/bin/python manage.py test search -v 2
```
Expected: all tests PASS (the 11 original + the new ones).

- [ ] **Step 5: Commit**

```bash
cd /home/anhnt2112/Documents/simple_search_tib
git add ui/search/views.py ui/search/tests.py
git commit -m "search: dispatch ?rerank=cluster|mmr in search_api"
```

---

### Task 6: UI — cheat menu rerank/lambda + flat gray tile background

**Files:**
- Modify: `ui/search/templates/search/index.html`

- [ ] **Step 1: Replace tile background with flat gray**

In `ui/search/templates/search/index.html`, find the `.tile { ... }` rule (the one with the four `linear-gradient` lines) and replace it with:

```css
    .tile {
      position: relative;
      aspect-ratio: 1 / 1;
      background: #d0d0d0;
      border-radius: 6px;
      overflow: hidden;
      display: flex;
      flex-direction: column;
    }
```

- [ ] **Step 2: Extend the cheat panel with Rerank + λ rows**

Find the `<div class="cheat-panel" id="cheatPanel" hidden>` block. Replace its inner content (everything inside the div, between the opening `<div ...>` and closing `</div>`) with:

```html
      <h4>Cheat menu</h4>
      <div class="field-row">
        <label for="topK">Top K</label>
        <select id="topK">
          <option value="10">10</option>
          <option value="20">20</option>
          <option value="50">50</option>
          <option value="100">100</option>
          <option value="200">200</option>
          <option value="500">500</option>
          <option value="1000" selected>1000</option>
          <option value="2000">2000</option>
        </select>
      </div>
      <div class="field-row">
        <label for="rerank">Rerank</label>
        <select id="rerank">
          <option value="none" selected>None</option>
          <option value="cluster">Cluster (knee)</option>
          <option value="mmr">MMR</option>
        </select>
      </div>
      <div class="field-row">
        <label for="mmrLambda">λ (MMR)</label>
        <select id="mmrLambda" disabled>
          <option value="0.3">0.3</option>
          <option value="0.5">0.5</option>
          <option value="0.7" selected>0.7</option>
          <option value="0.9">0.9</option>
        </select>
      </div>
```

- [ ] **Step 3: Wire JS — add rerank/lambda refs, enable/disable lambda, append to URL, update status**

In the `<script>` block, find the line:
```js
    const $topK = document.getElementById('topK');
```
Add immediately after it:
```js
    const $rerank = document.getElementById('rerank');
    const $mmrLambda = document.getElementById('mmrLambda');

    $rerank.addEventListener('change', () => {
      $mmrLambda.disabled = ($rerank.value !== 'mmr');
    });
```

Find the `buildSearchUrl` function and replace it with:

```js
    function buildSearchUrl(q) {
      const u = new URL('/api/search/', window.location.origin);
      u.searchParams.set('q', q);
      selectedCats.forEach(c => u.searchParams.append('categories[]', c));
      u.searchParams.set('top', $topK.value);
      u.searchParams.set('rerank', $rerank.value);
      if ($rerank.value === 'mmr') {
        u.searchParams.set('mmr_lambda', $mmrLambda.value);
      }
      return u.toString();
    }
```

Find the line in `renderResults` that ends with `…top=${$topK.value}\`;` and replace the `$status.textContent = ...;` line with:

```js
      const rerankLabel = $rerank.value === 'mmr'
        ? `mmr(λ=${$mmrLambda.value})`
        : $rerank.value;
      $status.textContent = `${body.items.length} shown · cut@${body.cut_at}/${body.total} · elbow=${elbow} · top=${$topK.value} · rerank=${rerankLabel}`;
```

- [ ] **Step 4: Smoke-test the UI manually**

Run from `ui/`:
```
.venv/bin/python manage.py runserver 8001
```

Then in a browser open `http://localhost:8001/`:
- Confirm the tiles now have a flat gray background (no checker pattern).
- Open ⚙ Cheat — confirm three rows: Top K, Rerank, λ (MMR).
- Confirm λ is disabled until Rerank=MMR.
- Note: this requires a live Milvus + fg-clip-2; if those aren't running, the UI will show an "embedding_service_unavailable" or "milvus_unavailable" error in the status bar — that is expected and **not** a regression. The structural test is that the JS doesn't error in DevTools console.

Stop the server with Ctrl-C.

- [ ] **Step 5: Commit**

```bash
cd /home/anhnt2112/Documents/simple_search_tib
git add ui/search/templates/search/index.html
git commit -m "ui: rerank+lambda controls in cheat menu, flat gray tile bg"
```

---

### Task 7: Final full-suite check + summary

- [ ] **Step 1: Run the entire `search` test suite**

Run from `ui/`:
```
.venv/bin/python manage.py test search -v 2
```
Expected: every test PASS, including the new `RerankClusterTests` (4), `RerankMMRTests` (4), the extended `KneedleCutTests` (5), and the extended `SearchApiTests` (8). Total ≥ 23 tests.

- [ ] **Step 2: Verify no Python lint regressions**

Run from `ui/`:
```
.venv/bin/python -c "import search.rerank; import search.views; print('imports OK')"
```
Expected: `imports OK`.

- [ ] **Step 3: Skim `git log --oneline` to confirm commit history is sensible**

Run:
```
git -C /home/anhnt2112/Documents/simple_search_tib log --oneline -8
```
Expected: 6 new commits in order — settings, kneedle, rerank cluster, rerank mmr, views dispatch, ui template.

---

## File Structure Summary

| File | Status | Responsibility |
|------|--------|----------------|
| `ui/tib/settings.py` | modified | Two new env-driven constants. |
| `ui/search/kneedle.py` | modified | Optional `min_for_knee` param, default 20. |
| `ui/search/rerank.py` | **new** | Pure rerank functions: `cluster_rerank`, `mmr_rerank`, `RERANK_METHODS`. |
| `ui/search/views.py` | modified | Param parsers + dispatch to rerank methods, embedding output_fields. |
| `ui/search/templates/search/index.html` | modified | Cheat menu rows + flat gray tile. |
| `ui/search/tests.py` | modified | New `RerankClusterTests`, `RerankMMRTests`, extended `KneedleCutTests`, `SearchApiTests`. |

## Out of scope (do not implement)

- Cross-encoder rerank.
- A/B compare UI.
- Persisting cheat-menu state across reloads.
- Per-dataset auto-tuning of threshold / λ.
