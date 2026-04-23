"""Hybrid BM25 + BGE-M3 candidate-pool construction (§3.1).

Used during dataset preparation to subsample each user's long history
(mean 784, max 19K records) down to a fixed-size pool that preserves
records informative for view-change prediction:

    pool(u, x) = top-N records of Ru ranked by RRF(BM25(cu, ·), BGE-M3(cu, ·))

where cu is the delta comment for post x. The HuggingFace release
``holi-lab/ReCAP_datatset`` already has this pool stored per row with the
fused score in ``rrf_score``, so most users do not need to run this module.
It is shipped as a reference implementation for researchers reconstructing
the pipeline from raw Reddit dumps.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from recap.retrieval.bge import BGERetriever
from recap.retrieval.bm25 import BM25Retriever


@dataclass
class PooledPassage:
    passage_idx: int
    passage: str
    bm25_rank: Optional[int] = None
    bge_rank: Optional[int] = None
    rrf_score: float = 0.0
    source: str = "hybrid"
    extras: Dict[str, float] = field(default_factory=dict)


def rrf_merge(rankings: Sequence[Sequence[int]], *, k: int = 60) -> Dict[int, float]:
    """Reciprocal Rank Fusion. Given N ranked lists of item indices, return
    a dict mapping each unique index to its fused score.

        RRF(i) = Σ_r 1 / (k + rank_r(i))

    with ``k = 60`` as the conventional default (Cormack et al. 2009).
    """
    scores: Dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, start=1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank)
    return scores


class HybridCandidatePool:
    """Build a mixed BM25 + BGE-M3 candidate pool for a single user.

    Paper §3.1 caps the per-post pool at 100 records. Default ``max_pool_size``
    matches this.
    """

    def __init__(
        self,
        bge_retriever: BGERetriever,
        *,
        rrf_k: int = 60,
        max_pool_size: int = 100,
    ):
        self.bge = bge_retriever
        self.rrf_k = rrf_k
        self.max_pool_size = max_pool_size

    def build(
        self,
        query: str,
        passages: Sequence[str],
        *,
        top_k: Optional[int] = None,
    ) -> List[PooledPassage]:
        if not passages:
            return []
        top_k = top_k if top_k is not None else self.max_pool_size

        bm25 = BM25Retriever(passages)
        bm25_hits = bm25.rank(query, top_k=len(passages))
        bge_hits = self.bge.rank(query, passages, top_k=len(passages))

        bm25_ranking = [hit.index for hit in bm25_hits]
        bge_ranking = [hit.index for hit in bge_hits]

        fused = rrf_merge([bm25_ranking, bge_ranking], k=self.rrf_k)
        bm25_rank_map = {idx: rank for rank, idx in enumerate(bm25_ranking, start=1)}
        bge_rank_map = {idx: rank for rank, idx in enumerate(bge_ranking, start=1)}

        pooled = [
            PooledPassage(
                passage_idx=idx,
                passage=passages[idx],
                bm25_rank=bm25_rank_map.get(idx),
                bge_rank=bge_rank_map.get(idx),
                rrf_score=score,
                source="hybrid",
            )
            for idx, score in fused.items()
        ]
        pooled.sort(key=lambda p: p.rrf_score, reverse=True)
        return pooled[:top_k]
