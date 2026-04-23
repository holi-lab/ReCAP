#!/usr/bin/env python
"""PAG baseline (Richardson et al. 2023) — per-passage summarization +
concatenation.

For each post, take the top-k selected passages and summarize each
independently, then concatenate the per-passage summaries as the user profile.

Input JSONL schema (one row per post)::

    {"post_id": str, "post": str,
     "selected_passages": [str, ...]}  # or "user_history": [{"body": str, ...}]

Output JSONL schema appends a ``profile`` field:

    {..., "profile": "<concatenated per-passage summaries>"}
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

LOG = logging.getLogger(__name__)
PROMPT_PATH = Path(__file__).parent / "prompts" / "prompt.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the PAG baseline.")
    parser.add_argument("--data", type=Path, required=True,
                        help="JSONL with posts + selected passages.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=["local", "openrouter"], default="openrouter")
    parser.add_argument("--model", type=str, default="meta-llama/llama-3.1-8b-instruct")
    parser.add_argument("--prompt", type=Path, default=PROMPT_PATH)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--passage-field", type=str, default="selected_passages",
                        help="Row field holding the pre-retrieved passages.")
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
    # Fall back to the raw HF `user_history` / legacy `passages` column.
    return _extract(row)


async def _summarize_passage(profiler, prompt_path, passage: str, max_tokens: int) -> str:
    """PAG's prompt takes a single ``{passage}`` placeholder — we render it
    via the shared profiler by passing passages_text=passage so the
    {passages} slot expands to the raw passage text."""
    if isinstance(profiler, OpenRouterProfiler):
        return await profiler.generate(
            prompt_path, passages=[passage], temperature=0.0, max_tokens=max_tokens,
        )
    if isinstance(profiler, LocalProfiler):
        return await asyncio.to_thread(
            profiler.generate, prompt_path, [passage], "",
            temperature=0.0, max_tokens=max_tokens,
        )
    raise TypeError(f"Unsupported profiler type {type(profiler)!r}")


async def run() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

    profiler = create_profiler(backend=args.backend, model_name=args.model)

    rows = read_jsonl(args.data)
    if args.limit:
        rows = rows[: args.limit]
    LOG.info("Running PAG on %d posts", len(rows))

    out_rows = []
    for row in rows:
        passages = _extract_passages(row, args.passage_field)
        summaries = []
        for p in passages:
            summary = await _summarize_passage(profiler, args.prompt, p, args.max_tokens)
            summaries.append(summary.strip())
        out = dict(row)
        out["profile"] = "\n\n".join(
            f"[Passage {i + 1}]\n{s}" for i, s in enumerate(summaries)
        )
        out_rows.append(out)

    write_jsonl(args.output, out_rows)
    LOG.info("Wrote %d rows → %s", len(out_rows), args.output)


def main() -> None:
    asyncio.run(run())


if __name__ == "__main__":
    main()
