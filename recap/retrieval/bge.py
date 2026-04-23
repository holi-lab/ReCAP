"""BGE-M3 dense retriever for user-record retrieval (§3.2 retrieval stage).

Uses ``sentence-transformers`` with the ``BAAI/bge-m3`` backbone. Supports
loading a fine-tuned checkpoint produced by ``recap.training.retriever_finetune``.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Union

import numpy as np

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None  # type: ignore


@dataclass
class RetrievalHit:
    index: int
    score: float
    passage: str


class BGERetriever:
    """Embedding-based retriever. Builds an in-memory index per user."""

    def __init__(
        self,
        model_name_or_path: str = "BAAI/bge-m3",
        *,
        max_seq_length: int = 8192,
        device: Optional[str] = None,
        normalize: bool = True,
    ):
        if SentenceTransformer is None:
            raise ImportError(
                "sentence-transformers is required. `pip install sentence-transformers`."
            )
        self.model = SentenceTransformer(model_name_or_path, device=device)
        self.model.max_seq_length = max_seq_length
        self.normalize = normalize

    def encode(
        self,
        texts: Sequence[str],
        *,
        batch_size: int = 32,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        return self.model.encode(
            list(texts),
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
            convert_to_numpy=True,
            normalize_embeddings=self.normalize,
        )

    def rank(
        self,
        query: str,
        passages: Sequence[str],
        *,
        top_k: int = 5,
        batch_size: int = 32,
    ) -> List[RetrievalHit]:
        if not passages:
            return []
        query_emb = self.encode([query], batch_size=1)[0]
        passage_embs = self.encode(list(passages), batch_size=batch_size)
        scores = passage_embs @ query_emb  # cosine similarity when normalized
        order = np.argsort(-scores)[:top_k]
        return [
            RetrievalHit(index=int(i), score=float(scores[i]), passage=passages[i])
            for i in order
        ]

    @classmethod
    def from_local(cls, path: Union[str, Path], **kwargs) -> "BGERetriever":
        return cls(model_name_or_path=str(path), **kwargs)
