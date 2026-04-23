#!/usr/bin/env python
"""HSUMM baseline (Zhong et al. 2024) — three-stage hierarchical summarization.

Stage 1: For each group of 5 passages, summarize (a) raw history content and
         (b) inferred person traits separately.
Stage 2: Summarize every 5 stage-1 summaries into a longer overall summary.
Stage 3: Summarize the stage-2 summaries into a single overall profile.

For users with ≤ 5 passages, stage 1 output is used as the overall profile.

Input JSONL schema (public HF row — ``holi-lab/ReCAP_datatset``)::

    {"post_id": str,
     "user_history": [{"body": str, "created_utc": int|None, ...}, ...]}

Output JSONL appends a ``profile`` field = "[History Summary]\n\n<history>\n\n[Person Summary]\n\n<person>".
"""
from __future__ import annotations

import argparse
import logging
import random
from pathlib import Path
from typing import Any, Dict, List

from baselines.hsumm.summarizer import LlamaProfiler
from recap.data.schema import extract_passage_entries
from recap.utils.io import read_jsonl, write_jsonl
from recap.utils.seeding import set_global_seed

LOG = logging.getLogger(__name__)

PROMPTS_DIR = Path(__file__).parent / "prompts"
HISTORY_PROMPT = PROMPTS_DIR / "history_prompt.yaml"
PERSON_PROMPT = PROMPTS_DIR / "person_prompt.yaml"
HISTORY_OVERALL_PROMPT = PROMPTS_DIR / "history_overall_prompt.yaml"
PERSON_OVERALL_PROMPT = PROMPTS_DIR / "person_overall_prompt.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the HSUMM baseline.")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=str, default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.6)
    parser.add_argument("--max-model-len", type=int, default=15000)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--chunk-size", type=int, default=5)
    parser.add_argument("--max-passages", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def _build_profile(history: str, person: str) -> str:
    return f"[History Summary]\n\n{history}\n\n[Person Summary]\n\n{person}"


def _summarize(profiler: LlamaProfiler, prompt: Path, passages: List[str], max_tokens: int) -> str:
    return profiler.generate(
        prompt_name=str(prompt),
        temperature=0.0,
        max_tokens=max_tokens,
        passages=passages,
    )


def _sorted_passages(row: Dict[str, Any], max_passages: int, rng: random.Random) -> List[str]:
    entries = extract_passage_entries(row)
    if len(entries) > max_passages:
        entries = rng.sample(entries, max_passages)
    entries = sorted(entries, key=lambda e: e.get("created_utc") or 0)
    return [e["body"] for e in entries]


def _hsumm_for_row(
    profiler: LlamaProfiler, passages: List[str], *, chunk_size: int, max_tokens: int,
) -> str:
    # Stage 1: per-chunk history + person summaries.
    h1, p1 = [], []
    for i in range(0, len(passages), chunk_size):
        chunk = passages[i : i + chunk_size]
        h1.append(_summarize(profiler, HISTORY_PROMPT, chunk, max_tokens))
        p1.append(_summarize(profiler, PERSON_PROMPT, chunk, max_tokens))
    if len(passages) <= chunk_size:
        return _build_profile(h1[-1], p1[-1])

    # Stage 2: summarize groups of stage-1 summaries.
    h2, p2 = [], []
    for i in range(0, len(h1), chunk_size):
        h2.append(_summarize(profiler, HISTORY_OVERALL_PROMPT, h1[i : i + chunk_size], max_tokens))
        p2.append(_summarize(profiler, PERSON_OVERALL_PROMPT, p1[i : i + chunk_size], max_tokens))
    if len(h1) <= chunk_size:
        return _build_profile(h2[-1], p2[-1])

    # Stage 3: final summary of stage-2.
    h3 = _summarize(profiler, HISTORY_OVERALL_PROMPT, h2, max_tokens)
    p3 = _summarize(profiler, PERSON_OVERALL_PROMPT, p2, max_tokens)
    return _build_profile(h3, p3)


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    set_global_seed(args.seed)

    profiler = LlamaProfiler(
        model_name=args.model,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
    )

    rows = read_jsonl(args.data)
    if args.limit:
        rows = rows[: args.limit]
    LOG.info("Running HSUMM on %d posts", len(rows))

    rng = random.Random(args.seed)
    out_rows: List[Dict[str, Any]] = []
    for row in rows:
        passages = _sorted_passages(row, args.max_passages, rng)
        if not passages:
            continue
        profile = _hsumm_for_row(
            profiler, passages, chunk_size=args.chunk_size, max_tokens=args.max_tokens,
        )
        out = dict(row)
        out["profile"] = profile
        out_rows.append(out)

    write_jsonl(args.output, out_rows)
    LOG.info("Wrote %d rows → %s", len(out_rows), args.output)


if __name__ == "__main__":
    main()
