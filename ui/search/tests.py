"""Search-app unit tests."""
from __future__ import annotations

import numpy as np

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


from search.rerank import mmr_rerank
from search.florence_rerank import (
    _bm25_corpus_scores,
    _fuzzy_token_set,
    _text_sim_corpus,
    florence_rerank,
)


class FlorenceRerankTests(TestCase):
    def test_empty_input_safe(self):
        items, scores = florence_rerank([], [], "anything", {})
        self.assertEqual(items, [])
        self.assertEqual(scores, [])

    def test_bm25_scores_increase_with_term_overlap(self):
        docs = [
            ["dress", "with", "handbag"],
            ["blue", "sky"],
            ["dress"],
        ]
        scores = _bm25_corpus_scores(["dress"], docs)
        # Doc 0 and 2 both contain "dress"; doc 1 does not.
        self.assertGreater(scores[0], 0.0)
        self.assertGreater(scores[2], 0.0)
        self.assertEqual(scores[1], 0.0)

    def test_fuzzy_exact_match_is_one(self):
        self.assertEqual(_fuzzy_token_set(["dress"], "a red dress"), 1.0)
        # Unrelated tokens share a few characters with SequenceMatcher but the
        # score should be well below the exact-match ceiling.
        self.assertLess(_fuzzy_token_set(["dress"], "xyz abc"), 0.5)

    def test_text_sim_corpus_in_zero_one(self):
        texts = ["red dress with handbag", "blue sky", "dress"]
        sims = _text_sim_corpus("dress", texts)
        for s in sims:
            self.assertGreaterEqual(float(s), 0.0)
            self.assertLessEqual(float(s), 1.0)

    def test_strong_text_signal_promotes_item(self):
        # CLIP scores essentially tied; only id=1 has matching caption →
        # final ranking should put id=1 first.
        items = [
            {"id": 0, "score": 0.80},
            {"id": 1, "score": 0.79},
            {"id": 2, "score": 0.78},
        ]
        meta = {
            0: {"caption": "blue sky", "regions": [], "objects": [], "ocr": ""},
            1: {"caption": "red dress with handbag", "regions": ["dress", "handbag"],
                "objects": ["dress", "handbag"], "ocr": ""},
            2: {"caption": "white shoes", "regions": [], "objects": ["shoe"], "ocr": ""},
        }
        out, _ = florence_rerank(items, [0.80, 0.79, 0.78], "red dress handbag", meta)
        self.assertEqual(out[0]["id"], 1)

    def test_clip_dominates_when_text_signals_absent(self):
        items = [{"id": 0}, {"id": 1}, {"id": 2}]
        meta = {}  # no florence metadata → only clip drives the result
        out, _ = florence_rerank(items, [0.1, 0.9, 0.5], "anything", meta)
        self.assertEqual([it["id"] for it in out], [1, 2, 0])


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


class SearchApiRerankTests(TestCase):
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
    def test_search_api_cutoff_none_keeps_all(self, mock_mc, _embed):
        # 100 scores with a clear elbow — knee would cut, but cutoff=none should not.
        scores = [0.9] * 5 + [0.2] * 95
        mock_mc.get_collection.return_value.search.return_value = self._fake_hits(scores)
        resp = Client().get("/api/search/", {"q": "x", "cutoff": "none"})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["cutoff"], "none")
        self.assertEqual(body["cut_at"], 100)
        self.assertIsNone(body["elbow_score"])

    @patch("search.views.embed_text", return_value=[0.0] * 768)
    @patch("search.views.milvus_client")
    def test_search_api_cutoff_percent_uses_top_threshold(self, mock_mc, _embed):
        # Scores 1.0..0.01 step 0.01 (100 items). pct=0.5 → keep score >= 0.5
        scores = [1.0 - 0.01 * i for i in range(100)]
        mock_mc.get_collection.return_value.search.return_value = self._fake_hits(scores)
        resp = Client().get(
            "/api/search/", {"q": "x", "cutoff": "percent", "cutoff_pct": "0.5"}
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["cutoff"], "percent")
        # top = 1.0, threshold = 0.5, kept = scores >= 0.5 → 51 items (1.0 .. 0.50)
        self.assertEqual(body["cut_at"], 51)
        self.assertAlmostEqual(body["elbow_score"], 0.5, places=5)

    @patch("search.views.embed_text", return_value=[0.0] * 768)
    @patch("search.views.milvus_client")
    def test_search_api_cutoff_knee_default_matches_old_behavior(self, mock_mc, _embed):
        # With default (knee) cutoff, a clear elbow at index 5 should still cut.
        scores = [0.9] * 5 + [0.2] * 95
        mock_mc.get_collection.return_value.search.return_value = self._fake_hits(scores)
        resp = Client().get("/api/search/", {"q": "x"})  # cutoff defaults to knee
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["cutoff"], "knee")
        self.assertLess(body["cut_at"], 100)
        self.assertIsNotNone(body["elbow_score"])

    @patch("search.views.embed_text", return_value=[0.0] * 768)
    @patch("search.views.milvus_client")
    def test_search_api_cutoff_invalid_pct_falls_back_to_default(self, mock_mc, _embed):
        scores = [1.0 - 0.01 * i for i in range(100)]
        mock_mc.get_collection.return_value.search.return_value = self._fake_hits(scores)
        resp = Client().get(
            "/api/search/",
            {"q": "x", "cutoff": "percent", "cutoff_pct": "5.0"},  # out of (0, 1]
        )
        body = resp.json()
        # Default CUTOFF_PCT_DEFAULT is 0.5 → keep score >= 0.5 → 51 items.
        self.assertEqual(body["cut_at"], 51)
        self.assertEqual(body["cutoff_pct"], 0.5)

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

    @patch("search.views.load_florence_metadata")
    @patch("search.views.embed_text", return_value=[0.0] * 768)
    @patch("search.views.milvus_client")
    def test_search_api_rerank_florence_reorders(self, mock_mc, _embed, mock_load):
        # Three results; only id=1 has a caption matching the query → should
        # be promoted above id=0 even though id=0 has a slightly higher CLIP.
        scores = [0.81, 0.80, 0.79]
        mock_mc.get_collection.return_value.search.return_value = self._fake_hits(scores)
        mock_load.return_value = {
            0: {"caption": "blue sky", "regions": [], "objects": [], "ocr": ""},
            1: {"caption": "a red dress with handbag", "regions": ["dress", "handbag"],
                "objects": ["dress", "handbag"], "ocr": ""},
            2: {"caption": "white shoes", "regions": [], "objects": ["shoe"], "ocr": ""},
        }
        resp = Client().get("/api/search/", {"q": "red dress handbag", "rerank": "florence"})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["rerank"], "florence")
        self.assertEqual(len(body["items"]), 3)
        self.assertEqual(body["items"][0]["id"], 1)

    @patch("search.views.load_florence_metadata", return_value={})
    @patch("search.views.embed_text", return_value=[0.0] * 768)
    @patch("search.views.milvus_client")
    def test_search_api_rerank_florence_falls_back_when_metadata_empty(self, mock_mc, _embed, _load):
        scores = [0.9 - 0.001 * i for i in range(30)]
        mock_mc.get_collection.return_value.search.return_value = self._fake_hits(scores)
        resp = Client().get("/api/search/", {"q": "x", "rerank": "florence"})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["rerank"], "none")

    @patch("search.views.qwen_score_images")
    @patch("search.views.embed_text", return_value=[0.0] * 768)
    @patch("search.views.milvus_client")
    def test_first_page_rerank_qwen_reorders_top_n(self, mock_mc, _embed, mock_qwen):
        # 10 items, qwen scores reverse the top-5 ordering.
        scores = [0.9 - 0.01 * i for i in range(10)]
        mock_mc.get_collection.return_value.search.return_value = self._fake_hits(scores)
        # 10 qwen scores: ids 0-4 high (0.1..0.5), ids 5-9 low (0.05..0.01).
        # Sort desc → [4, 3, 2, 1, 0, 5, 6, 7, 8, 9].
        mock_qwen.return_value = [0.1, 0.2, 0.3, 0.4, 0.5, 0.05, 0.04, 0.03, 0.02, 0.01]
        resp = Client().get("/api/search/", {
            "q": "x",
            "cutoff": "none",
            "first_page_rerank": "qwen_fp8",
            "first_page_top": "50",
        })
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["first_page_rerank"], "qwen_fp8")
        self.assertEqual(body["first_page_top"], 50)
        ids = [it["id"] for it in body["items"]]
        self.assertEqual(ids, [4, 3, 2, 1, 0, 5, 6, 7, 8, 9])
        # Single call to qwen with all 10 URLs (cutoff=none kept all, top=50 caps at 10).
        mock_qwen.assert_called_once()
        _q, urls = mock_qwen.call_args.args
        self.assertEqual(len(urls), 10)

    @patch("search.views.qwen_score_images")
    @patch("search.views.embed_text", return_value=[0.0] * 768)
    @patch("search.views.milvus_client")
    def test_first_page_rerank_falls_back_when_qwen_errors(self, mock_mc, _embed, mock_qwen):
        from search.qwen_client import QwenError
        scores = [0.9 - 0.01 * i for i in range(10)]
        mock_mc.get_collection.return_value.search.return_value = self._fake_hits(scores)
        mock_qwen.side_effect = QwenError("connection refused")
        resp = Client().get("/api/search/", {
            "q": "x",
            "cutoff": "none",
            "first_page_rerank": "qwen_fp8",
        })
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        # Fallback: response reports "none" so UI doesn't claim it ran.
        self.assertEqual(body["first_page_rerank"], "none")
        # Order is the original (CLIP) order.
        self.assertEqual([it["id"] for it in body["items"][:3]], [0, 1, 2])

    @patch("search.views.embed_text", return_value=[0.0] * 768)
    @patch("search.views.milvus_client")
    def test_first_page_rerank_default_is_none(self, mock_mc, _embed):
        scores = [0.9 - 0.01 * i for i in range(10)]
        mock_mc.get_collection.return_value.search.return_value = self._fake_hits(scores)
        resp = Client().get("/api/search/", {"q": "x", "cutoff": "none"})
        body = resp.json()
        self.assertEqual(body["first_page_rerank"], "none")
        self.assertEqual(body["first_page_top"], 0)

    @patch("search.views.embed_text", return_value=[0.0] * 768)
    @patch("search.views.milvus_client")
    def test_search_api_rerank_falls_back_when_embedding_missing(self, mock_mc, _embed):
        # Hits without an embedding field → cluster path should warn + fall back.
        def _fake_hits_no_vec(scores):
            hits = []
            for i, s in enumerate(scores):
                h = MagicMock()
                h.distance = s
                entity_dict = {
                    "clipart_id": i,
                    "clipart_name": f"name {i}",
                    "url": f"https://x/{i}.png",
                    "category": "weiß",
                    "embedding": None,
                }
                h.entity.get = lambda key, _d=entity_dict: _d[key]
                hits.append(h)
            return [hits]

        scores = [0.9 - 0.01 * i for i in range(30)]
        mock_mc.get_collection.return_value.search.return_value = _fake_hits_no_vec(scores)
        resp = Client().get("/api/search/", {"q": "x", "rerank": "cluster"})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        # Fallback to "none" semantics: rerank reported as "none", elbow_score set
        # (kneedle ran on the 30-element list).
        self.assertEqual(body["rerank"], "none")
