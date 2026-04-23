"""Query-Generator preference-pair construction (Appendix D.4).

Input JSONL (per post), produced upstream by the QG candidate-generation step:

    {
      "post_id": ...,
      "post": ...,
      "expansion_base": ...,               # stage-1 question (stage-2 only)
      "augmented_generated": [str, ...],   # stage-2 candidate queries  (mode="augment")
      "augmented_ndcg5":    [float, ...],  # NDCG@5 utility scores
      "expansion_generated": [str, ...],   # stage-1 candidate questions (mode="expansion")
      "expansion_ndcg5":    [float, ...],
    }

For each candidate, compute global score quantiles across the corpus (paper
Appendix D.4: per-predictor thresholds Table 10). Pairs are formed from
candidates in the positive quantile × negative quantile with a minimum margin
of 0.10, and we cap at ``--max-pairs-per-post`` preference pairs per post.

Output JSONL is consumed directly by ``recap.training.query_generator_dpo``.
"""
from __future__ import annotations

import argparse
import itertools
import logging
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

LOG = logging.getLogger(__name__)

MODE_CONFIG: Dict[str, Dict[str, str]] = {
    "stage1": {
        "score_key": "expansion_ndcg5",
        "query_key": "expansion_generated",
        "prompt_name": "user_focused_question.yaml",
    },
    "stage2": {
        "score_key": "augmented_ndcg5",
        "query_key": "augmented_generated",
        "prompt_name": "post_contextualized_query.yaml",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build DPO preference pairs for the Query Generator.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=sorted(MODE_CONFIG.keys()), required=True)
    parser.add_argument("--pos-threshold", type=float, default=None,
                        help="Absolute positive threshold (Table 10: Llama-8B 0.65, "
                             "Llama-70B 0.75, GPT-4o-mini 0.55). Mutually exclusive with --pos-quantile.")
    parser.add_argument("--neg-threshold", type=float, default=None,
                        help="Absolute negative threshold (Table 10: Llama-8B 0.55, "
                             "Llama-70B 0.65, GPT-4o-mini 0.45).")
    parser.add_argument("--pos-quantile", type=float, default=None,
                        help="Alternate to --pos-threshold. Global quantile in [0, 1].")
    parser.add_argument("--neg-quantile", type=float, default=None,
                        help="Alternate to --neg-threshold. Global quantile in [0, 1].")
    parser.add_argument("--margin", type=float, default=0.10,
                        help="Minimum pairwise margin (Appendix D.4: 0.10).")
    parser.add_argument("--max-pairs-per-post", type=int, default=8)
    parser.add_argument("--prompts-root", type=Path, default=None,
                        help="Root dir for stage-1/stage-2 prompt YAMLs; defaults to recap/query_generator/prompts/.")
    return parser.parse_args()


def _resolve_prompt_path(prompts_root: Path | None, prompt_name: str) -> Path:
    if prompts_root is None:
        prompts_root = Path(__file__).resolve().parents[1] / "query_generator" / "prompts"
    return prompts_root / prompt_name


def _resolve_thresholds(rows, args, score_key: str) -> Tuple[float, float]:
    if args.pos_threshold is not None and args.neg_threshold is not None:
        return float(args.pos_threshold), float(args.neg_threshold)
    if args.pos_quantile is not None and args.neg_quantile is not None:
        pool: List[float] = []
        for row in rows:
            pool.extend(float(x) for x in row.get(score_key, []) if isinstance(x, (int, float)))
        if not pool:
            raise ValueError(f"No scores found under key {score_key!r}.")
        arr = np.asarray(pool, dtype=np.float64)
        return float(np.quantile(arr, args.pos_quantile)), float(np.quantile(arr, args.neg_quantile))
    raise SystemExit(
        "Provide either (--pos-threshold and --neg-threshold) or "
        "(--pos-quantile and --neg-quantile)."
    )


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

    from recap.utils.io import load_yaml, read_jsonl, write_jsonl

    mode_cfg = MODE_CONFIG[args.mode]
    prompt_path = _resolve_prompt_path(args.prompts_root, mode_cfg["prompt_name"])
    prompt = load_yaml(prompt_path)
    system = (prompt.get("system_prompt") or "").strip()
    user_template = (prompt.get("user_prompt") or "").strip()

    rows = read_jsonl(args.input)
    pos_threshold, neg_threshold = _resolve_thresholds(rows, args, mode_cfg["score_key"])
    LOG.info("Thresholds: pos≥%.4f neg≤%.4f margin≥%.4f", pos_threshold, neg_threshold, args.margin)

    out: List[Dict[str, Any]] = []
    reasons: Counter[str] = Counter()

    for row in rows:
        post = str(row.get("post", ""))
        scores = [float(x) for x in row.get(mode_cfg["score_key"], []) if isinstance(x, (int, float))]
        queries = [str(q).strip() for q in row.get(mode_cfg["query_key"], [])]
        n = min(len(scores), len(queries))
        if n == 0:
            reasons["missing_candidates"] += 1
            continue
        scores, queries = scores[:n], queries[:n]

        if args.mode == "stage2":
            user = user_template.format(
                post=post,
                user_focused_question=str(row.get("expansion_base", "")).strip(),
            )
        else:
            user = user_template.format(post=post)

        pos = [(i, s) for i, s in enumerate(scores) if s >= pos_threshold]
        neg = [(i, s) for i, s in enumerate(scores) if s <= neg_threshold]
        if not pos or not neg:
            reasons["empty_pools"] += 1
            continue

        pairs = []
        for (ci, cs), (ri, rs) in itertools.product(pos, neg):
            if cs - rs < args.margin:
                continue
            chosen = queries[ci]
            rejected = queries[ri]
            if not chosen or not rejected or chosen == rejected:
                continue
            pairs.append({
                "post_id": row.get("post_id"),
                "system": system,
                "prompt": user,
                "chosen": chosen,
                "rejected": rejected,
                "info": {
                    "mode": args.mode,
                    "chosen_score": round(cs, 6),
                    "rejected_score": round(rs, 6),
                    "margin": round(cs - rs, 6),
                },
            })
        if not pairs:
            reasons["no_pairs_after_margin"] += 1
            continue
        pairs.sort(key=lambda p: p["info"]["margin"], reverse=True)
        out.extend(pairs[: args.max_pairs_per_post])

    write_jsonl(args.output, out)
    LOG.info("Wrote %d QG DPO pairs → %s", len(out), args.output)
    for reason, count in reasons.most_common():
        LOG.info("Skip: %s × %d", reason, count)


if __name__ == "__main__":
    main()
