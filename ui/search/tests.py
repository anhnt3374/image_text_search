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
