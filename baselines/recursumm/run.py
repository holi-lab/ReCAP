#!/usr/bin/env python
"""RecurSumm baseline (Wang et al. 2025) — recursive summarization over the
full user history.

Sort passages by created_utc, chunk into groups of 5, and update a running
summary by feeding each group's summary back in alongside the next group.

Input JSONL schema (public HF row — ``holi-lab/ReCAP_datatset``)::

    {"post_id": str, "post": str,
     "user_history": [{"body": str, "created_utc": int|None, ...}, ...]}

Output JSONL appends a ``profile`` field (the final recursive summary).
"""
from __future__ import annotations

import argparse
import logging
import random
from pathlib import Path
from typing import Any, Dict, List

from baselines.recursumm.summarizer import LlamaProfiler
from recap.data.schema import extract_passage_entries
from recap.utils.io import read_jsonl, write_jsonl
from recap.utils.seeding import set_global_seed

LOG = logging.getLogger(__name__)
PROMPT_PATH = Path(__file__).parent / "prompts" / "recursive_summ_prompt.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the RecurSumm baseline.")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=str, default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--prompt", type=Path, default=PROMPT_PATH)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.6)
    parser.add_argument("--max-model-len", type=int, default=15000)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--chunk-size", type=int, default=5)
    parser.add_argument("--max-passages", type=int, default=100,
                        help="Cap passages per post (paper: sample 100 then sort by time).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def _sorted_passages(row: Dict[str, Any], max_passages: int, rng: random.Random) -> List[str]:
    entries = extract_passage_entries(row)
    if len(entries) > max_passages:
        entries = rng.sample(entries, max_passages)
    entries = sorted(entries, key=lambda e: e.get("created_utc") or 0)
    return [e["body"] for e in entries]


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
    LOG.info("Running RecurSumm on %d posts", len(rows))

    rng = random.Random(args.seed)
    out_rows: List[Dict[str, Any]] = []
    for row in rows:
        passages = _sorted_passages(row, args.max_passages, rng)
        summary = ""
        for i in range(0, len(passages), args.chunk_size):
            chunk = passages[i : i + args.chunk_size]
            summary = profiler.generate(
                prompt_name=str(args.prompt),
                temperature=0.0,
                max_tokens=args.max_tokens,
                summary=summary if summary else "No summary provided yet.",
                passages=chunk,
            )
        out = dict(row)
        out["profile"] = summary
        out_rows.append(out)

    write_jsonl(args.output, out_rows)
    LOG.info("Wrote %d rows → %s", len(out_rows), args.output)


if __name__ == "__main__":
    main()
