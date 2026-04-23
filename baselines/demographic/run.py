#!/usr/bin/env python
"""Demographic-style profiling baseline (Hackenburg et al. 2025; Salvi et al.
2024) — a single-pass Llama prompt that extracts demographic / value attributes
from retrieved passages.

Input JSONL should already contain retrieved passages — typically the output
of ``baselines/hyde/run.py`` or ``scripts/run_pipeline.py`` with retrieval-only
configuration. Input row schema::

    {"post_id": str, "post": str,
     "selected_passages": [str, ...]}   # or "user_history": [{"body": str, ...}]

Output JSONL appends a ``profile`` field.
"""
from __future__ import annotations

import argparse
import asyncio
import logging
from pathlib import Path
from typing import Any, Dict, List

from recap.profiler import create_profiler
from recap.profiler.profiler import LocalProfiler, OpenRouterProfiler
from recap.utils.io import read_jsonl, write_jsonl
from recap.utils.seeding import set_global_seed

LOG = logging.getLogger(__name__)
PROMPT_PATH = Path(__file__).parent / "prompts" / "demographic_prompt.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Demographic profiling baseline.")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=["local", "openrouter"], default="openrouter")
    parser.add_argument("--model", type=str, default="meta-llama/llama-3.1-8b-instruct")
    parser.add_argument("--prompt", type=Path, default=PROMPT_PATH)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--passage-field", type=str, default="selected_passages")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def _extract_passages(row: Dict[str, Any], field: str) -> List[str]:
    from recap.data.schema import extract_passages as _extract

    raw = row.get(field)
    if raw:
        out: List[str] = []
        for entry in raw:
            if isinstance(entry, str):
                text = entry
            elif isinstance(entry, dict):
                text = entry.get("passage") or entry.get("body") or ""
            else:
                text = str(entry)
            if text.strip():
                out.append(text.strip())
        return out
    return _extract(row)


async def _generate(profiler, prompt_path, passages, post, max_tokens):
    if isinstance(profiler, OpenRouterProfiler):
        return await profiler.generate(
            prompt_path, passages=passages, post=post,
            temperature=0.0, max_tokens=max_tokens,
        )
    if isinstance(profiler, LocalProfiler):
        return await asyncio.to_thread(
            profiler.generate, prompt_path, passages, post,
            temperature=0.0, max_tokens=max_tokens,
        )
    raise TypeError(f"Unsupported profiler type {type(profiler)!r}")


async def run() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    set_global_seed(args.seed)

    profiler = create_profiler(backend=args.backend, model_name=args.model)

    rows = read_jsonl(args.data)
    if args.limit:
        rows = rows[: args.limit]
    LOG.info("Running Demographic profiler on %d posts", len(rows))

    out_rows: List[Dict[str, Any]] = []
    for row in rows:
        passages = _extract_passages(row, args.passage_field)
        profile = await _generate(
            profiler, str(args.prompt), passages, row.get("post", ""), args.max_tokens,
        )
        out = dict(row)
        out["profile"] = profile.strip()
        out_rows.append(out)

    write_jsonl(args.output, out_rows)
    LOG.info("Wrote %d rows → %s", len(out_rows), args.output)


def main() -> None:
    asyncio.run(run())


if __name__ == "__main__":
    main()
