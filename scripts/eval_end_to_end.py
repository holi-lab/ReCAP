#!/usr/bin/env python
"""Reproduce Tables 2 / 4 / 5 — end-to-end evaluation.

Takes predictions produced by ``scripts/run_pipeline.py`` and aggregates. The
metric switches on the per-row ``task_type`` recorded by the pipeline:

- ``binary`` (CMV, PRISM): F1 + AUC over yes/no probabilities.
- ``mcq``    (OpinionQA):  accuracy of the argmax option vs. the gold option.

Rows of different task types can be mixed in a single file; both aggregates are
reported if applicable.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from recap.pipeline.metrics import accuracy, auc_roc, binary_f1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate end-to-end metrics.")
    parser.add_argument("--predictions", type=Path, required=True,
                        help="JSONL produced by run_pipeline.py.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    binary_true, binary_pred, binary_prob = [], [], []
    mcq_true, mcq_pred = [], []
    with args.predictions.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            task_type = row.get("task_type")
            # Legacy rows (no task_type) carry only `comments` — treat as binary.
            if task_type == "mcq":
                mcq = row.get("mcq") or {}
                gold = mcq.get("gold_index")
                pred = mcq.get("predicted_index")
                if gold is not None and pred is not None:
                    mcq_true.append(int(gold))
                    mcq_pred.append(int(pred))
            else:
                for c in row.get("comments") or []:
                    binary_true.append(int(c["label"]))
                    binary_pred.append(int(c["prediction"]))
                    binary_prob.append(float(c["p_yes"]))

    if not binary_true and not mcq_true:
        raise SystemExit("No predictions found.")
    if binary_true:
        print(
            f"[binary] n={len(binary_true)}  "
            f"F1={binary_f1(binary_true, binary_pred):.4f}  "
            f"AUC={auc_roc(binary_true, binary_prob):.4f}"
        )
    if mcq_true:
        print(f"[mcq]    n={len(mcq_true)}  Accuracy={accuracy(mcq_true, mcq_pred):.4f}")


if __name__ == "__main__":
    main()
