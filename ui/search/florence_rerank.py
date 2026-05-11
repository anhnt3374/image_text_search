"""Florence-2 metadata rerank.

Combines the CLIP cosine score with four text-based signals derived from
Florence-2 metadata (caption, dense region captions, object labels, OCR):

    final = 0.55*clip + 0.15*caption + 0.10*region + 0.10*object + 0.10*ocr

Each text signal (caption/region/object/ocr) is computed as:

    text_sim = 0.8 * bm25_norm + 0.2 * fuzzy

where `bm25_norm` is BM25 normalized to the per-query corpus max (so the top
match contributes 1.0) and `fuzzy` is a token-set similarity in [0, 1]
(SequenceMatcher per query token, averaged). Region and object scores take
the max across the item's per-region / per-object texts.
"""
from __future__ import annotations

import logging
import re
from collections import Counter
from difflib import SequenceMatcher

import numpy as np

logger = logging.getLogger(__name__)

# BM25 hyperparams
BM25_K1 = 1.5
BM25_B = 0.75

# Score blend
W_CLIP = 0.55
W_CAPTION = 0.15
W_REGION = 0.10
W_OBJECT = 0.10
W_OCR = 0.10

# Text-similarity blend
W_BM25 = 0.8
W_FUZZY = 0.2

_TOKEN_RE = re.compile(r"\w+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall((text or "").lower())


def _bm25_corpus_scores(
    query_tokens: list[str],
    docs: list[list[str]],
    k1: float = BM25_K1,
    b: float = BM25_B,
) -> np.ndarray:
    """Okapi BM25 scores for one query over `docs` (list of token lists)."""
    n = len(docs)
    if n == 0 or not query_tokens:
        return np.zeros(n, dtype=np.float32)

    doc_lens = np.array([len(d) for d in docs], dtype=np.float32)
    total = float(doc_lens.sum())
    avgdl = (total / n) if total > 0 else 1.0

    tf_dicts = [Counter(d) for d in docs]

    df: dict[str, int] = {}
    for tfd in tf_dicts:
        for tok in tfd:
            df[tok] = df.get(tok, 0) + 1

    scores = np.zeros(n, dtype=np.float32)
    for q in set(query_tokens):
        nq = df.get(q, 0)
        if nq == 0:
            continue
        idf = float(np.log((n - nq + 0.5) / (nq + 0.5) + 1.0))
        for i, tfd in enumerate(tf_dicts):
            tf = tfd.get(q, 0)
            if tf == 0:
                continue
            denom = tf + k1 * (1.0 - b + b * float(doc_lens[i]) / avgdl)
            scores[i] += idf * tf * (k1 + 1.0) / denom
    return scores


def _normalize_to_max(scores: np.ndarray) -> np.ndarray:
    if scores.size == 0:
        return scores
    m = float(scores.max())
    if m <= 0.0:
        return scores
    return scores / m


def _fuzzy_token_set(query_tokens: list[str], text: str) -> float:
    """Mean over query tokens of the best SequenceMatcher ratio to any text token."""
    if not query_tokens or not text:
        return 0.0
    t_tokens = set(_tokenize(text))
    if not t_tokens:
        return 0.0
    total = 0.0
    for qt in query_tokens:
        if qt in t_tokens:
            total += 1.0
            continue
        best = 0.0
        for tt in t_tokens:
            r = SequenceMatcher(None, qt, tt).ratio()
            if r > best:
                best = r
                if best >= 1.0:
                    break
        total += best
    return total / len(query_tokens)


def _text_sim_corpus(query: str, texts: list[str]) -> np.ndarray:
    """Per-text similarity in [0, 1] over a corpus of `texts`.

    BM25 is normalized so the corpus max is 1.0; fuzzy is per-text, in [0, 1].
    """
    n = len(texts)
    if n == 0:
        return np.zeros(0, dtype=np.float32)

    q_tokens = _tokenize(query)
    if not q_tokens:
        return np.zeros(n, dtype=np.float32)

    docs_tokens = [_tokenize(t) for t in texts]
    bm25 = _normalize_to_max(_bm25_corpus_scores(q_tokens, docs_tokens))
    fuzzy = np.array(
        [_fuzzy_token_set(q_tokens, t) for t in texts],
        dtype=np.float32,
    )
    return W_BM25 * bm25 + W_FUZZY * fuzzy


def _per_item_max_over_list(
    query: str, lists_per_item: list[list[str]]
) -> np.ndarray:
    """Flatten -> _text_sim_corpus -> scatter max back per item.

    A flat corpus is used so BM25 IDF is meaningful across items; the per-item
    score is the max of its entries.
    """
    n = len(lists_per_item)
    if n == 0:
        return np.zeros(0, dtype=np.float32)

    flat: list[str] = []
    owners: list[int] = []
    for i, lst in enumerate(lists_per_item):
        for t in lst:
            flat.append(t)
            owners.append(i)

    if not flat:
        return np.zeros(n, dtype=np.float32)

    per = _text_sim_corpus(query, flat)
    out = np.zeros(n, dtype=np.float32)
    for s, owner in zip(per, owners):
        if s > out[owner]:
            out[owner] = float(s)
    return out


def florence_rerank(
    items: list[dict],
    scores: list[float],
    query: str,
    metadata: dict[int, dict],
) -> tuple[list[dict], list[float]]:
    """Rerank by 0.55*clip + 0.15*caption + 0.10*region + 0.10*object + 0.10*ocr.

    `metadata[id]` is the normalized record produced by `florence_metadata.py`:
    {"caption": str, "regions": [str], "objects": [str], "ocr": str}. Items
    without metadata contribute only their CLIP score.
    """
    n = len(items)
    if n == 0:
        return [], []

    clip = np.asarray(scores, dtype=np.float32)

    captions: list[str] = []
    ocrs: list[str] = []
    region_lists: list[list[str]] = []
    object_lists: list[list[str]] = []
    for it in items:
        meta = metadata.get(int(it["id"]), {})
        captions.append(meta.get("caption") or "")
        ocrs.append(meta.get("ocr") or "")
        region_lists.append(list(meta.get("regions") or []))
        object_lists.append(list(meta.get("objects") or []))

    caption_score = _text_sim_corpus(query, captions)
    ocr_score = _text_sim_corpus(query, ocrs)
    region_score = _per_item_max_over_list(query, region_lists)
    object_score = _per_item_max_over_list(query, object_lists)

    final = (
        W_CLIP * clip
        + W_CAPTION * caption_score
        + W_REGION * region_score
        + W_OBJECT * object_score
        + W_OCR * ocr_score
    )

    order = np.argsort(-final)
    out_items = [items[i] for i in order]
    out_scores = [float(final[i]) for i in order]
    return out_items, out_scores
