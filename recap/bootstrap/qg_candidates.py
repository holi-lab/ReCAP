"""Generate Query-Generator training candidates (Appendix D.2-D.3).

For each post, this produces the raw material consumed by
``recap.bootstrap.query_preferences``:

    Stage 1 (one question per post, T=0):
        q_i^(1)  ← QG_base(prompt1, post)                    → ``expansion_base``

    Stage 2 (16 candidate queries per post, T=0.8):
        q_i,1..16^(2) ← QG_base(prompt2, post, q_i^(1))      → ``augmented_generated``

    NDCG@5 scoring (fixed BGE-M3 retriever, graded relevance = utility):
        s_i,j ← NDCG@5( retrieve_top5(q_i,j^(2)),  passage_f1_scores )
                                                               → ``augmented_ndcg5``

Input must already carry record-level ``passage_f1_scores`` (produced by
``recap.training.utility_scoring``). The retriever used for scoring is the
*base* ``BAAI/bge-m3`` — the retriever is not being evaluated here; the query
is. Use a fine-tuned retriever only if you want to target queries that work
well with your deployed retriever specifically.

Output JSONL is a drop-in for ``scripts/build_query_preferences.py --mode stage2``.
"""
from __future__ import annotations

import argparse
import asyncio
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

LOG = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate QG candidate queries + NDCG@5 scores.")
    parser.add_argument("--input", type=Path, required=True,
                        help="JSONL with post, user_history, passage_f1_scores (from score_utility).")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True,
                        help="YAML config with query_generator {backend, model, ...}.")
    parser.add_argument("--num-candidates", type=int, default=16,
                        help="Stage-2 candidates per post (paper: 16).")
    parser.add_argument("--stage1-temperature", type=float, default=0.0,
                        help="Temperature for the single stage-1 question (paper: 0.0).")
    parser.add_argument("--stage2-temperature", type=float, default=0.8,
                        help="Temperature for stage-2 candidates (paper: 0.8).")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--top-k", type=int, default=5,
                        help="Top-k records retrieved per candidate for NDCG@k (paper: 5).")
    parser.add_argument("--retriever-model", type=str, default="BAAI/bge-m3",
                        help="Frozen BGE-M3 checkpoint used for scoring.")
    parser.add_argument("--retriever-max-seq", type=int, default=8192)
    parser.add_argument("--retriever-device", type=str, default=None)
    parser.add_argument("--max-entries", type=int, default=None)
    parser.add_argument("--concurrency", type=int, default=8,
                        help="Concurrent post-level jobs (OpenRouter backend only).")
    parser.add_argument("--pick-best", action="store_true",
                        help="Also write ``retrieval_query`` = argmax NDCG@k candidate. "
                             "This is the field consumed by ``train_retriever.py`` and "
                             "``eval_retrieval.py``.")
    parser.add_argument("--dataset", choices=["cmv", "opinionqa", "prism"], default="cmv",
                        help="Selects which QG prompt pair to use (§4.3: OpinionQA / PRISM "
                             "use dataset-specific Stage-1/Stage-2 prompts).")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


async def _score_candidates(
    retriever,
    candidates: List[str],
    passages: List[str],
    passage_scores: List[float],
    *,
    top_k: int,
) -> List[float]:
    """For each candidate query, retrieve top-k passages and compute NDCG@k
    where graded relevance = the pre-computed persuasion utility."""
    import numpy as np

    from recap.pipeline.metrics import ndcg_at_k

    if not passages:
        return [0.0] * len(candidates)

    # Encode passages once per post, reuse across all candidates.
    passage_embs = retriever.encode(passages, show_progress_bar=False)
    query_embs = retriever.encode(candidates, show_progress_bar=False)

    scores_per_candidate: List[float] = []
    for q_emb in query_embs:
        sims = passage_embs @ q_emb
        top_idx = np.argsort(-sims)[:top_k]
        retrieved_relevance = [passage_scores[i] for i in top_idx]
        scores_per_candidate.append(
            ndcg_at_k(retrieved_relevance, passage_scores, top_k)
        )
    return scores_per_candidate


async def _process_post(
    qg,
    retriever,
    row: Dict[str, Any],
    *,
    num_candidates: int,
    stage1_temperature: float,
    stage2_temperature: float,
    max_tokens: int,
    top_k: int,
    pick_best: bool,
    stage1_prompt,
    stage2_prompt,
) -> Optional[Dict[str, Any]]:
    from recap.data.schema import extract_passages_and_scores, extract_post

    post = extract_post(row).strip()
    passages, passage_scores = extract_passages_and_scores(row)
    if not post or not passages:
        return None

    # Stage 1: one user-focused question (T≈0 by default).
    question = await qg.stage1(
        post, temperature=stage1_temperature, max_tokens=max_tokens,
        prompt_path=stage1_prompt,
    )
    # Stage 2: num_candidates retrieval queries (T>0) conditioned on the
    # same stage-1 question — sampled independently in parallel.
    candidates = await asyncio.gather(*[
        qg.stage2(
            post, question,
            temperature=stage2_temperature, max_tokens=max_tokens,
            prompt_path=stage2_prompt,
        )
        for _ in range(num_candidates)
    ])

    scores = await _score_candidates(
        retriever, list(candidates), passages, passage_scores, top_k=top_k,
    )

    out = dict(row)
    out["expansion_base"] = question
    out["augmented_generated"] = list(candidates)
    out["augmented_ndcg5"] = scores
    if pick_best and scores:
        best_idx = max(range(len(scores)), key=lambda i: scores[i])
        out["retrieval_query"] = candidates[best_idx]
        out["retrieval_query_ndcg"] = scores[best_idx]
    return out


async def run(args: argparse.Namespace) -> None:
    from recap.query_generator.generator import create_query_generator, prompt_paths_for
    from recap.retrieval import BGERetriever
    from recap.utils.io import load_yaml, read_jsonl, write_jsonl
    from recap.utils.seeding import set_global_seed

    set_global_seed(args.seed)
    stage1_prompt, stage2_prompt = prompt_paths_for(args.dataset)

    # Fail fast on obviously-broken input before loading any models.
    rows = read_jsonl(args.input)
    if args.max_entries:
        rows = rows[: args.max_entries]
    if not rows:
        raise RuntimeError(f"Input JSONL is empty: {args.input}")
    has_utility = any(
        any(float(v) > 0 for v in (row.get("passage_f1_scores") or {}).values())
        for row in rows
    )
    if not has_utility:
        raise RuntimeError(
            "None of the input rows carry non-zero `passage_f1_scores`. "
            "Run `scripts/score_utility.py` first to populate record-level "
            "persuasion utility scores before generating QG candidates."
        )

    cfg = load_yaml(args.config)
    qg = create_query_generator(**cfg["query_generator"])

    retriever = BGERetriever(
        model_name_or_path=args.retriever_model,
        max_seq_length=args.retriever_max_seq,
        device=args.retriever_device,
    )

    LOG.info("Generating QG candidates for %d posts (N=%d per post)",
             len(rows), args.num_candidates)

    sem = asyncio.Semaphore(args.concurrency)

    async def _guarded(row):
        async with sem:
            return await _process_post(
                qg, retriever, row,
                num_candidates=args.num_candidates,
                stage1_temperature=args.stage1_temperature,
                stage2_temperature=args.stage2_temperature,
                max_tokens=args.max_tokens,
                top_k=args.top_k,
                pick_best=args.pick_best,
                stage1_prompt=stage1_prompt,
                stage2_prompt=stage2_prompt,
            )

    results = await asyncio.gather(*[_guarded(r) for r in rows])
    out_rows = [r for r in results if r is not None]
    write_jsonl(args.output, out_rows)
    LOG.info("Wrote %d QG candidate rows → %s", len(out_rows), args.output)


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
