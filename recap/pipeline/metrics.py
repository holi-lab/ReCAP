"""Evaluation metrics used throughout the paper.

- ``binary_f1`` — binary F1 for CMV / PRISM view-change / preference prediction
  (Tables 2, 4 PRISM column).
- ``auc_roc``   — area under the ROC curve for yes/no probabilities (Tables 2, 4).
- ``accuracy``  — per-row 0/1 correctness, used for OpinionQA's MCQ column in
  Tables 4, 5 (§4.3).
- ``ndcg_at_k`` — normalized discounted cumulative gain (retrieval, Table 1).
- ``ncg_at_k``  — normalized cumulative gain (retrieval, Table 1).

The retrieval metrics take two score lists: the first is the rank-ordered
relevance of the *retrieved* top-k items, the second is the full pool of
candidate relevance scores used to compute the ideal (oracle) ranking. This
matches the Table 1 definition: "ideal" is the best you could do given the
user's entire record pool, not just the retrieved subset.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np


def binary_f1(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    """Binary F1 (positive class = 1 = delta / preferred) for view-change
    prediction. Returns 0.0 on empty input."""
    from sklearn.metrics import f1_score

    if not len(y_true):
        return 0.0
    return float(f1_score(y_true, y_pred, average="binary", zero_division=0))


def auc_roc(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """AUC under the ROC curve. Returns 0.5 when only one class is present."""
    from sklearn.metrics import roc_auc_score

    if len(set(y_true)) < 2:
        return 0.5
    return float(roc_auc_score(y_true, y_score))


def accuracy(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    """Per-example accuracy — used for OpinionQA's MCQ column (Tables 4, 5).

    ``y_true`` and ``y_pred`` are parallel sequences of option indices
    (1-indexed in this codebase, but any matching encoding works).
    """
    if not len(y_true):
        return 0.0
    correct = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp)
    return float(correct) / float(len(y_true))


def ncg_at_k(
    retrieved_scores: Sequence[float],
    all_scores: Sequence[float],
    k: int,
) -> float:
    """Normalized Cumulative Gain at k.

    ``retrieved_scores`` is the rank-ordered relevance of the top-k retrieved
    items (length ≤ k). ``all_scores`` is the full pool used to form the
    oracle top-k. Returns ``sum(retrieved) / sum(top_k(all_scores))``.
    """
    if not retrieved_scores or not all_scores:
        return 0.0
    retrieved = np.asarray(retrieved_scores[:k], dtype=np.float64)
    ideal = np.sort(np.asarray(all_scores, dtype=np.float64))[::-1][:k]
    denom = ideal.sum()
    if denom <= 0:
        return 0.0
    return float(retrieved.sum() / denom)


def _dcg_at_k(relevance_scores: Sequence[float], k: int) -> float:
    """Discounted Cumulative Gain at k (internal helper for ``ndcg_at_k``)."""
    if not relevance_scores:
        return 0.0
    relevance = np.asarray(relevance_scores[:k], dtype=np.float64)
    discounts = 1.0 / np.log2(np.arange(2, relevance.size + 2))
    return float(np.sum(relevance * discounts))


def ndcg_at_k(
    retrieved_scores: Sequence[float],
    all_scores: Sequence[float],
    k: int,
) -> float:
    """Normalized Discounted Cumulative Gain at k.

    ``retrieved_scores`` is the rank-ordered relevance of the top-k retrieved
    items (length ≤ k). ``all_scores`` is the full pool used to compute the
    ideal DCG (via ``sorted(all_scores, reverse=True)[:k]``).
    """
    if not retrieved_scores or not all_scores:
        return 0.0
    ideal = sorted(all_scores, reverse=True)
    dcg = _dcg_at_k(retrieved_scores, k)
    idcg = _dcg_at_k(ideal, k)
    if idcg <= 0:
        return 0.0
    return dcg / idcg
