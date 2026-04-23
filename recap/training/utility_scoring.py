"""Record-level persuasion utility scoring (§3.3.2).

For each post, partition the user records into groups of five, repeat the
grouping ``m`` times (paper uses m=3), generate ``samples_per_grouping``
profiles per group with the base profiler at T=0.7, and score each profile
by its binary F1 on the view-change prediction task against all comments
associated with the post.

A record's utility is the average F1 across all profiles that include it.

Input JSONL rows use the public HF schema:

    post_id, user_id, post,
    user_history           : list[{body, created_utc, type}]
    preferred_responses    : list[str]
    dispreferred_responses : list[str]

Output adds ``passage_f1_scores: {str(idx): float}`` where ``idx`` is the
position of the record within ``user_history``.
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import random
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

LOG = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute record-level persuasion utility scores.")
    parser.add_argument("--input", type=Path, required=True,
                        help="Raw JSONL with post, user_history, preferred/dispreferred_responses.")
    parser.add_argument("--output", type=Path, required=True,
                        help="Output JSONL with passage_f1_scores added.")
    parser.add_argument("--config", type=Path, required=True,
                        help="YAML config specifying profiler + predictor backends/models/prompts.")
    parser.add_argument("--task-type", choices=["binary", "mcq", "auto"], default="auto",
                        help="Supervision signal per §3.3.2: 'binary' uses F1 across "
                             "preferred/dispreferred responses (CMV, PRISM); 'mcq' uses "
                             "per-row accuracy on option selection (OpinionQA, §4.3). "
                             "'auto' detects from each row's shape.")
    parser.add_argument("--groupings-per-entry", type=int, default=3,
                        help="m — number of random group-of-5 partitions per post (paper default 3).")
    parser.add_argument("--samples-per-grouping", type=int, default=3,
                        help="Profiles generated per group (paper default 3 at T=0.7).")
    parser.add_argument("--passages-per-grouping", type=int, default=5)
    parser.add_argument("--profiler-temperature", type=float, default=0.7)
    parser.add_argument("--max-entries", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _partition_into_groups(
    indices: Sequence[int],
    group_size: int,
    rng: random.Random,
) -> List[List[int]]:
    """Shuffle and partition into contiguous groups of ``group_size`` (drop last
    if smaller to keep the group size uniform, matching the paper's recipe)."""
    order = list(indices)
    rng.shuffle(order)
    groups = [order[i : i + group_size] for i in range(0, len(order), group_size)]
    return [g for g in groups if len(g) == group_size]


async def _profile_group(
    profiler, prompt_path, passages, post, *, temperature, max_tokens, samples,
) -> List[str]:
    from recap.profiler.profiler import LocalProfiler, OpenRouterProfiler

    outputs: List[str] = []
    for _ in range(samples):
        if isinstance(profiler, OpenRouterProfiler):
            outputs.append(await profiler.generate(
                prompt_path, passages, post=post, temperature=temperature, max_tokens=max_tokens,
            ))
        elif isinstance(profiler, LocalProfiler):
            outputs.append(await asyncio.to_thread(
                profiler.generate, prompt_path, passages, post,
                temperature=temperature, max_tokens=max_tokens,
            ))
        else:
            raise TypeError(f"Unsupported profiler type {type(profiler)!r}")
    return outputs


async def _score_profile_binary(
    predictor,
    predictor_prompt_path,
    *,
    profile: str,
    post: str,
    preferred: Sequence[str],
    dispreferred: Sequence[str],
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
    predictor,
    predictor_prompt_path,
    *,
    profile: str,
    post: str,
    options: Sequence[str],
    options_block: str,
    gold_index: int,
) -> float:
    """Per-post accuracy for the MCQ task: 1.0 if the argmax option matches the
    gold option index (1-indexed), else 0.0. Scaled into ``[0, 1]`` so it
    aggregates the same way as CMV/PRISM F1 in ``_aggregate_passage_scores``.
    """
    num_options = len(options)
    if num_options < 2 or gold_index is None:
        return 0.0
    fn = getattr(predictor, "get_mcq_probs", None)
    if fn is None:
        raise RuntimeError(
            "predictor has no get_mcq_probs method; cannot score MCQ utility."
        )
    if asyncio.iscoroutinefunction(fn):
        probs = await fn(
            predictor_prompt_path,
            num_options=num_options,
            temperature=0.0,
            user_profile=profile,
            post=post,
            options_block=options_block,
        )
    else:
        probs = await asyncio.to_thread(
            fn,
            predictor_prompt_path,
            num_options=num_options,
            temperature=0.0,
            user_profile=profile,
            post=post,
            options_block=options_block,
        )
    predicted_idx = int(np.argmax(probs)) + 1
    return 1.0 if predicted_idx == gold_index else 0.0


def _aggregate_passage_scores(
    group_assignments: List[List[int]],
    profile_scores: List[float],
    profiles_per_group: int,
) -> Dict[int, float]:
    """Map each passage index to the mean F1 across profiles that included it."""
    agg: Dict[int, List[float]] = {}
    for group_idx, indices in enumerate(group_assignments):
        group_scores = profile_scores[
            group_idx * profiles_per_group : (group_idx + 1) * profiles_per_group
        ]
        for idx in indices:
            agg.setdefault(idx, []).extend(group_scores)
    return {idx: float(np.mean(scores)) if scores else 0.0 for idx, scores in agg.items()}


async def run(args: argparse.Namespace) -> None:
    from recap.data.schema import (
        detect_task_type,
        extract_comments,
        extract_mcq_gold_index,
        extract_mcq_options,
        extract_mcq_options_block,
        extract_passage_entries,
        extract_post,
        passages_column,
    )
    from recap.predictor import create_predictor
    from recap.profiler import create_profiler
    from recap.utils.io import load_yaml, read_jsonl, write_jsonl

    cfg = load_yaml(args.config)
    profiler = create_profiler(**cfg["profiler"])
    predictor = create_predictor(**cfg["predictor"])
    profiler_prompt_path = cfg["profiler_prompt"]
    predictor_prompt_path = cfg["predictor_prompt"]
    profiler_max_tokens = int(cfg.get("profiler_max_tokens", 1024))

    rows = read_jsonl(args.input)
    if args.max_entries:
        rows = rows[: args.max_entries]
    LOG.info("Scoring %d posts × %d groupings × %d profiles",
             len(rows), args.groupings_per_entry, args.samples_per_grouping)

    rng = random.Random(args.seed)
    out_rows: List[Dict[str, Any]] = []

    for row in rows:
        entries = extract_passage_entries(row)
        if not entries:
            continue
        post = extract_post(row)
        if not post:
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
            mcq_gold: Any = None
        else:  # mcq
            mcq_options = extract_mcq_options(row)
            mcq_options_block = extract_mcq_options_block(row)
            mcq_gold = extract_mcq_gold_index(row)
            if len(mcq_options) < 2 or mcq_gold is None:
                continue

        idx_to_text = {e["passage_idx"]: e["body"] for e in entries}
        all_indices = list(idx_to_text.keys())
        grouping_runs: List[List[List[int]]] = []
        for _ in range(args.groupings_per_entry):
            groups = _partition_into_groups(all_indices, args.passages_per_grouping, rng)
            grouping_runs.append(groups)

        flat_groups: List[List[int]] = [g for run in grouping_runs for g in run]
        profile_outputs: List[str] = []
        for group in flat_groups:
            group_texts = [idx_to_text[i] for i in group]
            profs = await _profile_group(
                profiler, profiler_prompt_path, group_texts, post,
                temperature=args.profiler_temperature,
                max_tokens=profiler_max_tokens,
                samples=args.samples_per_grouping,
            )
            profile_outputs.extend(profs)

        if task_type == "binary":
            score_tasks = [
                _score_profile_binary(
                    predictor, predictor_prompt_path,
                    profile=p, post=post,
                    preferred=preferred, dispreferred=dispreferred,
                )
                for p in profile_outputs
            ]
        else:
            score_tasks = [
                _score_profile_mcq(
                    predictor, predictor_prompt_path,
                    profile=p, post=post,
                    options=mcq_options, options_block=mcq_options_block,
                    gold_index=mcq_gold,
                )
                for p in profile_outputs
            ]
        profile_scores = await asyncio.gather(*score_tasks)

        passage_scores = _aggregate_passage_scores(
            flat_groups, profile_scores, args.samples_per_grouping
        )
        # Canonicalize the history field name + write back the scored row.
        row_out = dict(row)
        row_out["passages"] = passages_column(row)
        row_out["passage_f1_scores"] = {str(k): v for k, v in passage_scores.items()}
        out_rows.append(row_out)

    write_jsonl(args.output, out_rows)
    LOG.info("Wrote %d rows → %s", len(out_rows), args.output)


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
