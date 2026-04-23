"""Profile preference-pair construction (§3.3.1, Appendix C.1).

For each post:
  1. Randomly partition the user history into ``G = --groupings-per-entry`` groups
     of ``--passages-per-grouping`` records.
  2. For each grouping G_i, sample ``--num-candidates`` profiles across a
     temperature schedule using the base profiler — the candidate set Π_Gi.
  3. Score every profile with the predictor's binary F1 on the post's comments.
  4. Within each Π_Gi, select the top-``K`` profiles as positives and the
     bottom-``K`` as negatives (Appendix C.1: K = 4, i.e. top 25 % / bottom 25 %).
  5. Emit all positive × negative Cartesian pairs whose utility margin ≥ δ
     (Appendix C.1: δ = 0.05).

Each output row represents one (post, grouping, positive profile) and — critically —
stores the exact *grouping passages* that produced the profile, so the DPO
trainer replays the same prompt the candidates were generated under.
Downstream ``recap.training.profiler_dpo`` expands the ``negative_profiles``
list into the actual DPO training pairs.

Input JSONL schema (public HF row layout; see ``recap.data.schema``)::

    {"post_id": str, "post": str,
     "user_history": [{"body": str, ...}, ...],
     "preferred_responses": [str], "dispreferred_responses": [str]}

Output JSONL schema::

    {"post_id": str, "post": str, "grouping_idx": int,
     "grouping_passages": [str],        # the exact 5 records that produced the candidates
     "best_profile": str, "best_profile_score": float,
     "negative_profiles": [{"profile": str, "score": float}]}
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

LOG = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build profile DPO preference pairs.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True,
                        help="YAML with profiler + predictor backends/models/prompts.")
    parser.add_argument("--task-type", choices=["binary", "mcq", "auto"], default="auto",
                        help="Profile scoring signal: 'binary' uses F1 (CMV, PRISM); "
                             "'mcq' uses accuracy (OpinionQA, §4.3). 'auto' detects "
                             "from each row's shape.")
    parser.add_argument("--groupings-per-entry", type=int, default=10,
                        help="G — number of random passage groupings per post "
                             "(paper: 10). Set to 1 for a cheaper run.")
    parser.add_argument("--passages-per-grouping", type=int, default=5,
                        help="Number of passages per grouping (paper: 5).")
    parser.add_argument("--num-candidates", type=int, default=16,
                        help="Profiles per grouping (Appendix C.1: 16 → K=4 = top/bottom 25%%).")
    parser.add_argument("--top-k", type=int, default=4,
                        help="K — top-K positives / bottom-K negatives within each grouping (paper: 4).")
    parser.add_argument("--margin", type=float, default=0.05,
                        help="δ — minimum utility margin between chosen and rejected (paper: 0.05).")
    parser.add_argument("--temperatures", type=str, default="0.8,0.9,1.0,1.1",
                        help="Comma-separated temperature schedule cycled across the "
                             "candidates in each grouping.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-entries", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=1024)
    return parser.parse_args()


def _partition_into_groupings(
    passages: Sequence[str],
    *,
    groupings: int,
    group_size: int,
    rng: random.Random,
) -> List[List[str]]:
    """Produce ``groupings`` random samples of ``group_size`` passages each.
    If the user has fewer passages than ``group_size`` we fall back to using
    whatever's available, so the pipeline doesn't drop tiny-history posts."""
    texts = [t.strip() for t in passages if t and t.strip()]
    if not texts:
        return []
    out: List[List[str]] = []
    for _ in range(groupings):
        if len(texts) <= group_size:
            out.append(list(texts))
        else:
            out.append(rng.sample(texts, group_size))
    return out


async def _sample_profiles(
    profiler,
    prompt_path: str,
    passages: Sequence[str],
    post: str,
    *,
    num_candidates: int,
    temperatures: Sequence[float],
    max_tokens: int,
) -> List[Dict[str, Any]]:
    from recap.profiler.profiler import LocalProfiler, OpenRouterProfiler

    results: List[Dict[str, Any]] = []
    for i in range(num_candidates):
        t = float(temperatures[i % len(temperatures)])
        if isinstance(profiler, OpenRouterProfiler):
            text = await profiler.generate(
                prompt_path, list(passages), post=post,
                temperature=t, max_tokens=max_tokens,
            )
        elif isinstance(profiler, LocalProfiler):
            text = await asyncio.to_thread(
                profiler.generate, prompt_path, list(passages), post,
                temperature=t, max_tokens=max_tokens,
            )
        else:
            raise TypeError(f"Unsupported profiler type {type(profiler)!r}")
        results.append({"profile": text.strip(), "temperature": t})
    return results


async def _score_profile_binary(
    predictor, predictor_prompt_path,
    *, profile: str, post: str,
    preferred: Sequence[str], dispreferred: Sequence[str],
) -> float:
    from recap.pipeline.metrics import binary_f1

    y_true: List[int] = []
    y_pred: List[int] = []

    async def _one(comment: str, label: int):
        probs = await predictor.get_probs(
            predictor_prompt_path,
            temperature=0.0,
            user_profile=profile,
            post=post,
            comment=comment,
        )
        y_true.append(label)
        y_pred.append(int(probs[1] >= 0.5))

    tasks = [_one(c, 1) for c in preferred] + [_one(c, 0) for c in dispreferred]
    if not tasks:
        return 0.0
    await asyncio.gather(*tasks)
    return binary_f1(y_true, y_pred)


async def _score_profile_mcq(
    predictor, predictor_prompt_path,
    *, profile: str, post: str,
    options: Sequence[str], options_block: str, gold_index: int,
) -> float:
    """MCQ profile score — 1.0 if the argmax option matches the gold, else 0.0."""
    import numpy as np

    if len(options) < 2 or gold_index is None:
        return 0.0
    fn = getattr(predictor, "get_mcq_probs", None)
    if fn is None:
        raise RuntimeError(
            "predictor has no get_mcq_probs method; cannot score MCQ profile."
        )
    if asyncio.iscoroutinefunction(fn):
        probs = await fn(
            predictor_prompt_path,
            num_options=len(options),
            temperature=0.0,
            user_profile=profile,
            post=post,
            options_block=options_block,
        )
    else:
        probs = await asyncio.to_thread(
            fn,
            predictor_prompt_path,
            num_options=len(options),
            temperature=0.0,
            user_profile=profile,
            post=post,
            options_block=options_block,
        )
    predicted_idx = int(np.argmax(probs)) + 1
    return 1.0 if predicted_idx == gold_index else 0.0


async def _build_pairs_for_grouping(
    grouping_idx: int,
    grouping_passages: List[str],
    *,
    profiler, profiler_prompt, predictor, predictor_prompt,
    post: str,
    task_type: str,
    preferred: Sequence[str] = (),
    dispreferred: Sequence[str] = (),
    mcq_options: Sequence[str] = (),
    mcq_options_block: str = "",
    mcq_gold_index: Optional[int] = None,
    num_candidates: int, temperatures: Sequence[float],
    top_k: int, margin: float, max_tokens: int,
) -> List[Dict[str, Any]]:
    """Generate Π_Gi, score it, and emit all (top-K × bottom-K) rows that
    satisfy the δ margin."""
    candidates = await _sample_profiles(
        profiler, profiler_prompt, grouping_passages, post,
        num_candidates=num_candidates, temperatures=temperatures,
        max_tokens=max_tokens,
    )
    if task_type == "binary":
        score_tasks = [
            _score_profile_binary(
                predictor, predictor_prompt,
                profile=c["profile"], post=post,
                preferred=preferred, dispreferred=dispreferred,
            )
            for c in candidates
        ]
    else:
        score_tasks = [
            _score_profile_mcq(
                predictor, predictor_prompt,
                profile=c["profile"], post=post,
                options=mcq_options,
                options_block=mcq_options_block,
                gold_index=mcq_gold_index,
            )
            for c in candidates
        ]
    scores = await asyncio.gather(*score_tasks)
    for c, s in zip(candidates, scores):
        c["score"] = float(s)

    ranked = sorted(candidates, key=lambda c: c["score"], reverse=True)
    top = ranked[:top_k]
    bottom = ranked[-top_k:]
    if not top or not bottom:
        return []

    rows: List[Dict[str, Any]] = []
    for positive in top:
        negatives = [
            {"profile": r["profile"], "score": r["score"]}
            for r in bottom
            if (positive["score"] - r["score"]) >= margin
            and r["profile"] != positive["profile"]
        ]
        if not negatives:
            continue
        rows.append({
            "grouping_idx": grouping_idx,
            # Save the *exact* passages the candidates were generated from so
            # the DPO trainer feeds the model the same prompt context.
            "grouping_passages": list(grouping_passages),
            "best_profile": positive["profile"],
            "best_profile_score": positive["score"],
            "negative_profiles": negatives,
        })
    return rows


async def run(args: argparse.Namespace) -> None:
    from recap.data.schema import (
        detect_task_type,
        extract_comments,
        extract_mcq_gold_index,
        extract_mcq_options,
        extract_mcq_options_block,
        extract_passages,
        extract_post,
        extract_post_id,
    )
    from recap.predictor import create_predictor
    from recap.profiler import create_profiler
    from recap.utils.io import load_yaml, read_jsonl, write_jsonl

    cfg = load_yaml(args.config)
    profiler = create_profiler(**cfg["profiler"])
    predictor = create_predictor(**cfg["predictor"])
    profiler_prompt = cfg["profiler_prompt"]
    predictor_prompt = cfg["predictor_prompt"]

    rows = read_jsonl(args.input)
    if args.max_entries:
        rows = rows[: args.max_entries]

    temperatures = [float(t) for t in args.temperatures.split(",") if t.strip()]
    rng = random.Random(args.seed)

    out_rows: List[Dict[str, Any]] = []
    for row in rows:
        post = extract_post(row)
        passages = extract_passages(row)
        if not post or not passages:
            continue

        task_type = args.task_type if args.task_type != "auto" else detect_task_type(row)
        if task_type == "binary":
            comments = extract_comments(row)
            preferred = [c["text"] for c in comments if c["label"] == 1]
            dispreferred = [c["text"] for c in comments if c["label"] == 0]
            if not preferred and not dispreferred:
                continue
            mcq_options: List[str] = []
            mcq_options_block = ""
            mcq_gold: Optional[int] = None
        else:  # mcq
            preferred = dispreferred = ()
            mcq_options = extract_mcq_options(row)
            mcq_options_block = extract_mcq_options_block(row)
            mcq_gold = extract_mcq_gold_index(row)
            if len(mcq_options) < 2 or mcq_gold is None:
                continue

        groupings = _partition_into_groupings(
            passages,
            groupings=args.groupings_per_entry,
            group_size=args.passages_per_grouping,
            rng=rng,
        )
        if not groupings:
            continue

        for grouping_idx, grouping_passages in enumerate(groupings):
            partial_rows = await _build_pairs_for_grouping(
                grouping_idx, grouping_passages,
                profiler=profiler, profiler_prompt=profiler_prompt,
                predictor=predictor, predictor_prompt=predictor_prompt,
                post=post, task_type=task_type,
                preferred=preferred, dispreferred=dispreferred,
                mcq_options=mcq_options, mcq_options_block=mcq_options_block,
                mcq_gold_index=mcq_gold,
                num_candidates=args.num_candidates, temperatures=temperatures,
                top_k=args.top_k, margin=args.margin, max_tokens=args.max_tokens,
            )
            for r in partial_rows:
                out_rows.append({
                    "post_id": extract_post_id(row),
                    "post": post,
                    **r,
                })

    write_jsonl(args.output, out_rows)
    LOG.info("Wrote %d profile DPO rows → %s", len(out_rows), args.output)


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
