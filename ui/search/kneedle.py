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
