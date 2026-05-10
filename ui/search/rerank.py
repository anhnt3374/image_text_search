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
