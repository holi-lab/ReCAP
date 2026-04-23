#!/usr/bin/env python
"""Reproduce Table 1 (§4.1) — retrieval quality measured by utility-based
NCG@5 / NDCG@5.

For each query strategy, rank the user's record pool, compute NCG@5 and
NDCG@5 where graded relevance is the pre-computed record-level persuasion
utility (``passage_f1_scores``), and average across posts.

This script reads *utility-scored* JSONL rows — the output of
``scripts/score_utility.py``. For the "ours" strategy, each row should also
carry the QG stage-2 retrieval query (``scripts/generate_qg_candidates.py``
with ``--pick-best`` writes it as ``retrieval_query``).

Strategies
----------
- ``random``  Shuffle passages; report the mean over ``--num-random-runs``.
- ``bm25``    BM25 with the raw post as the query.
- ``bge``     BGE-M3 with the raw post as the query (``BGE-Post`` in paper).
- ``ours``    BGE-M3 with the precomputed retrieval query stored on each row.

Example::

    python scripts/eval_retrieval.py \\
        --input data/cmv/val_qg_candidates.jsonl \\
        --strategies random,bm25,bge,ours --k 5
"""
from __future__ import annotations

import argparse
import logging
import random
import statistics
from pathlib import Path
from typing import List, Sequence

from recap.data import extract_passages_and_scores
from recap.pipeline.metrics import ncg_at_k, ndcg_at_k
from recap.retrieval import BGERetriever, BM25Retriever
from recap.utils.io import read_jsonl

LOG = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reproduce Table 1 retrieval evaluation.")
    parser.add_argument("--input", type=Path, required=True,
                        help="Utility-scored JSONL (from score_utility.py). "
                             "For 'ours', must also carry --query-field.")
    parser.add_argument("--strategies", default="random,bm25,bge,ours",
                        help="Comma-separated subset of: random,bm25,bge,ours")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--query-field", type=str, default="retrieval_query",
                        help="Row field holding the precomputed retrieval query for "
                             "strategy=ours (default: retrieval_query).")
    parser.add_argument("--num-random-runs", type=int, default=10)
    parser.add_argument("--bge-model", default="BAAI/bge-m3")
    parser.add_argument("--bge-device", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _rank_random(scores: Sequence[float], rng: random.Random, k: int) -> List[float]:
    order = list(range(len(scores)))
    rng.shuffle(order)
    return [scores[i] for i in order[:k]]


def _rank_with_retriever(retriever, query, passages, scores, k) -> List[float]:
    if not query:
        return [0.0] * k
    if isinstance(retriever, BM25Retriever):
        hits = retriever.rank(query, top_k=k)
    else:
        hits = retriever.rank(query, passages, top_k=k)
    return [scores[hit.index] for hit in hits]


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

    strategies = [s.strip() for s in args.strategies.split(",") if s.strip()]
    allowed = {"random", "bm25", "bge", "ours"}
    unknown = set(strategies) - allowed
    if unknown:
        raise SystemExit(f"Unknown strategies: {unknown}. Choose from {sorted(allowed)}.")

    rows = read_jsonl(args.input)
    if args.limit:
        rows = rows[: args.limit]
    LOG.info("Loaded %d utility-scored rows from %s", len(rows), args.input)

    bge: BGERetriever | None = None
    if "bge" in strategies or "ours" in strategies:
        bge = BGERetriever(args.bge_model, device=args.bge_device)

    rng = random.Random(args.seed)
    ncg_per_strategy = {s: [] for s in strategies}
    ndcg_per_strategy = {s: [] for s in strategies}

    for row in rows:
        passages, scores = extract_passages_and_scores(row)
        if not passages or not any(s > 0 for s in scores):
            continue
        post = row.get("post", "") or ""
        precomputed_query = row.get(args.query_field) or ""

        for strategy in strategies:
            if strategy == "random":
                ncg_runs: List[float] = []
                ndcg_runs: List[float] = []
                for _ in range(args.num_random_runs):
                    relevance = _rank_random(scores, rng, args.k)
                    ncg_runs.append(ncg_at_k(relevance, scores, args.k))
                    ndcg_runs.append(ndcg_at_k(relevance, scores, args.k))
                ncg_per_strategy["random"].append(statistics.mean(ncg_runs))
                ndcg_per_strategy["random"].append(statistics.mean(ndcg_runs))
                continue

            if strategy == "bm25":
                retriever = BM25Retriever(passages)
                relevance = _rank_with_retriever(retriever, post, passages, scores, args.k)
            elif strategy == "bge":
                relevance = _rank_with_retriever(bge, post, passages, scores, args.k)
            elif strategy == "ours":
                relevance = _rank_with_retriever(bge, precomputed_query, passages, scores, args.k)
            else:  # unreachable (validated above)
                continue

            ncg_per_strategy[strategy].append(ncg_at_k(relevance, scores, args.k))
            ndcg_per_strategy[strategy].append(ndcg_at_k(relevance, scores, args.k))

    header = f"{'Strategy':<12} {'NCG@' + str(args.k):>10} {'NDCG@' + str(args.k):>12}  {'n':>6}"
    print(f"\n{header}")
    print("-" * len(header))
    for strategy in strategies:
        ncgs = ncg_per_strategy[strategy]
        ndcgs = ndcg_per_strategy[strategy]
        if not ncgs:
            print(f"{strategy:<12} {'(no data)':>10}")
            continue
        print(
            f"{strategy:<12} {statistics.mean(ncgs):>10.4f} {statistics.mean(ndcgs):>12.4f}  {len(ncgs):>6}"
        )


if __name__ == "__main__":
    main()
