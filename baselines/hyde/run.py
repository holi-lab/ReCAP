#!/usr/bin/env python
"""HyDE baseline (Gao et al. 2023) — generate a hypothetical past user
passage from the post, then retrieve against the user's history with it.

Input JSONL schema (public HF row — ``holi-lab/ReCAP_datatset``)::

    {"post_id": str, "post": str,
     "user_history": [{"body": str, ...}, ...]}

Output JSONL appends a ``selected_passages`` field (top-k retrieved passages)
and a ``hyde_query`` field (the generated hypothetical passage).
"""
from __future__ import annotations

import argparse
import logging
import random
from pathlib import Path
from typing import Any, Dict, List

from baselines.hyde.hyde_generator import LlamaRewriter
from recap.data.schema import extract_passages
from recap.retrieval import BM25Retriever
from recap.retrieval.bge import BGERetriever
from recap.utils.io import read_jsonl, write_jsonl
from recap.utils.seeding import set_global_seed

LOG = logging.getLogger(__name__)
PROMPT_PATH = Path(__file__).parent / "prompts" / "hyde_prompt.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the HyDE retrieval baseline.")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--retrieval-method", choices=["bm25", "bge"], default="bge")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--rewriter-model", type=str,
                        default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--embed-model", type=str, default="BAAI/bge-m3")
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.6)
    parser.add_argument("--max-model-len", type=int, default=15000)
    parser.add_argument("--prompt", type=Path, default=PROMPT_PATH)
    parser.add_argument("--max-passages", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def _sampled_passages(row: Dict[str, Any], max_passages: int, rng: random.Random) -> List[str]:
    texts = extract_passages(row)
    if len(texts) > max_passages:
        texts = rng.sample(texts, max_passages)
    return texts


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    set_global_seed(args.seed)

    rewriter = LlamaRewriter(
        model_name=args.rewriter_model,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
    )
    bge = BGERetriever(args.embed_model) if args.retrieval_method == "bge" else None

    rows = read_jsonl(args.data)
    if args.limit:
        rows = rows[: args.limit]
    LOG.info("Running HyDE (%s) on %d posts", args.retrieval_method, len(rows))

    rng = random.Random(args.seed)
    out_rows: List[Dict[str, Any]] = []
    for row in rows:
        post = row.get("post", "")
        passages = _sampled_passages(row, args.max_passages, rng)
        if not passages:
            continue

        hyde_query = rewriter.generate(
            prompt_name=str(args.prompt),
            temperature=0.0,
            max_tokens=512,
            post=post,
        )

        if args.retrieval_method == "bm25":
            retriever = BM25Retriever(passages)
            hits = retriever.rank(hyde_query, top_k=args.top_k)
        else:
            hits = bge.rank(hyde_query, passages, top_k=args.top_k)

        out = dict(row)
        out["hyde_query"] = hyde_query
        out["selected_passages"] = [hit.passage for hit in hits]
        out["selected_scores"] = [float(hit.score) for hit in hits]
        out_rows.append(out)

    write_jsonl(args.output, out_rows)
    LOG.info("Wrote %d rows → %s", len(out_rows), args.output)


if __name__ == "__main__":
    main()
