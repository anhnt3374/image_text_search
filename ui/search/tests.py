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
