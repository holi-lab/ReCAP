#!/usr/bin/env python
"""Download raw splits from the HuggingFace dataset ``holi-lab/ReCAP_datatset``
and emit dataset statistics matching Table 8 of the paper.

Works for all three datasets (CMV / OpinionQA / PRISM). The HF raw splits are
the canonical source; for reconstruction from the original dumps see
``docs/data.md``.
"""
from __future__ import annotations

import argparse
import logging
import statistics
from pathlib import Path

from recap.data import (
    detect_task_type,
    extract_comments,
    extract_mcq_gold_index,
    extract_mcq_options,
    extract_passages,
    extract_user_id,
    load_raw_split,
)
from recap.data.hf import HF_DATASET_REPO

LOG = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download HF raw splits and report stats."
    )
    parser.add_argument("--dataset", choices=["cmv", "opinionqa", "prism"], default="cmv")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Defaults to data/<dataset>/.")
    parser.add_argument("--report-stats", action="store_true",
                        help="Compute and print Table 8-style statistics.")
    parser.add_argument("--splits", default="train,val,test")
    return parser.parse_args()


def _stats_binary(rows):
    history_lens, preferred, dispreferred = [], [], []
    for row in rows:
        history_lens.append(len(extract_passages(row)))
        comments = extract_comments(row)
        preferred.append(sum(1 for c in comments if c["label"] == 1))
        dispreferred.append(sum(1 for c in comments if c["label"] == 0))
    return history_lens, preferred, dispreferred


def _stats_mcq(rows):
    history_lens, num_options, gold_present = [], [], 0
    for row in rows:
        history_lens.append(len(extract_passages(row)))
        options = extract_mcq_options(row)
        num_options.append(len(options))
        if extract_mcq_gold_index(row) is not None:
            gold_present += 1
    return history_lens, num_options, gold_present


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

    output_dir = args.output_dir or Path("data") / args.dataset
    output_dir.mkdir(parents=True, exist_ok=True)

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    LOG.info("Downloading %s splits from %s: %s", args.dataset, HF_DATASET_REPO, splits)

    for split in splits:
        dataset = load_raw_split(args.dataset, split)
        out_path = output_dir / f"{split}.jsonl"
        dataset.to_json(str(out_path))
        LOG.info("Wrote %d rows → %s", len(dataset), out_path)
        if not args.report_stats:
            continue
        rows = list(dataset)
        users = {extract_user_id(row) for row in rows if extract_user_id(row)}
        print(f"\n[{args.dataset}:{split}]")
        print(f"  # Posts:            {len(rows)}")
        print(f"  # Unique users:     {len(users)}")
        task = detect_task_type(rows[0]) if rows else "binary"
        if task == "binary":
            history_lens, preferred, dispreferred = _stats_binary(rows)
            if history_lens:
                print(f"  User history —       min {min(history_lens)}, max {max(history_lens)}, "
                      f"mean {statistics.mean(history_lens):.2f}, median {statistics.median(history_lens)}")
            if preferred:
                print(f"  Preferred resps —    min {min(preferred)}, mean {statistics.mean(preferred):.2f}, "
                      f"median {statistics.median(preferred)}")
            if dispreferred:
                print(f"  Dispreferred resps — min {min(dispreferred)}, mean {statistics.mean(dispreferred):.2f}, "
                      f"median {statistics.median(dispreferred)}")
        else:
            history_lens, num_options, gold_present = _stats_mcq(rows)
            if history_lens:
                print(f"  User history —       min {min(history_lens)}, max {max(history_lens)}, "
                      f"mean {statistics.mean(history_lens):.2f}, median {statistics.median(history_lens)}")
            if num_options:
                print(f"  Options per item —   min {min(num_options)}, max {max(num_options)}, "
                      f"mean {statistics.mean(num_options):.2f}")
            print(f"  Rows w/ gold answer: {gold_present} / {len(rows)}")


if __name__ == "__main__":
    main()
