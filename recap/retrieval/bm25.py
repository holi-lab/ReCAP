"""BM25 sparse retriever (Okapi, via ``rank_bm25``).

Used both as a standalone baseline and as one leg of the hybrid candidate-pool
construction described in §3.1.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Sequence

from rank_bm25 import BM25Okapi


@dataclass
class RetrievalHit:
    index: int
    score: float
    passage: str


_TOKEN_RE = re.compile(r"[A-Za-z0-9']+")


def tokenize(text: str) -> List[str]:
    return [tok.lower() for tok in _TOKEN_RE.findall(text or "")]


class BM25Retriever:
    def __init__(self, passages: Sequence[str]):
        self.passages = list(passages)
        self._tokenized = [tokenize(p) for p in self.passages]
        self.index = BM25Okapi(self._tokenized) if self._tokenized else None

    def rank(self, query: str, *, top_k: int = 5) -> List[RetrievalHit]:
        if self.index is None:
            return []
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self.index.get_scores(tokens)
        top_indices = scores.argsort()[::-1][:top_k]
        return [
            RetrievalHit(index=int(i), score=float(scores[i]), passage=self.passages[i])
            for i in top_indices
        ]
