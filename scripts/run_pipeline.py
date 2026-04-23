#!/usr/bin/env python
"""End-to-end inference: Query Generator → Retriever → Profiler → Predictor.

Examples:
    # CMV (binary F1/AUC):
    python scripts/run_pipeline.py \\
        --config configs/inference/pipeline_llama8b.yaml \\
        --dataset cmv --split test --limit 10 \\
        --output outputs/cmv_test_predictions.jsonl

    # OpinionQA (MCQ accuracy, §4.3):
    python scripts/run_pipeline.py \\
        --config configs/inference/pipeline_llama8b_opinionqa.yaml \\
        --dataset opinionqa --split test \\
        --output outputs/opinionqa_test_predictions.jsonl

    # PRISM (binary F1/AUC, §4.3):
    python scripts/run_pipeline.py \\
        --config configs/inference/pipeline_llama8b_prism.yaml \\
        --dataset prism --split test \\
        --output outputs/prism_test_predictions.jsonl
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
from pathlib import Path

from recap.data import (
    detect_task_type,
    extract_comments,
    extract_mcq_gold_index,
    extract_mcq_options,
    extract_mcq_options_block,
    extract_passages,
    extract_post,
    extract_post_id,
    load_raw_split,
)
from recap.pipeline.inference import build_pipeline_from_config
from recap.pipeline.metrics import accuracy, auc_roc, binary_f1
from recap.utils.io import load_yaml

LOG = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the ReCAP inference pipeline.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset", choices=["cmv", "opinionqa", "prism"], default=None,
                        help="Override the `dataset` field in the config.")
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=None, help="Override the config's top_k.")
    return parser.parse_args()


async def main_async() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

    config = load_yaml(args.config)
    if args.top_k is not None:
        config["top_k"] = args.top_k
    if args.dataset is not None:
        config["dataset"] = args.dataset

    dataset_name = (args.dataset or config.get("dataset") or "cmv").strip().lower()
    pipeline = build_pipeline_from_config(config)
    task_type = pipeline.task_type

    dataset = load_raw_split(dataset_name, args.split)
    rows = list(dataset)
    if args.limit:
        rows = rows[: args.limit]
    LOG.info(
        "Running pipeline (task=%s) on %d rows from %s:%s",
        task_type, len(rows), dataset_name, args.split,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Binary aggregation buffers (CMV / PRISM).
    binary_true: list[int] = []
    binary_pred: list[int] = []
    binary_prob: list[float] = []
    # MCQ aggregation buffers (OpinionQA).
    mcq_true: list[int] = []
    mcq_pred: list[int] = []

    with args.output.open("w", encoding="utf-8") as fout:
        for row in rows:
            row_task = detect_task_type(row)
            if row_task != task_type:
                LOG.warning(
                    "Row %s task_type=%s but pipeline configured as %s; skipping.",
                    extract_post_id(row), row_task, task_type,
                )
                continue

            if task_type == "binary":
                result = await pipeline.run_instance(
                    post_id=extract_post_id(row),
                    post=extract_post(row),
                    passages=extract_passages(row),
                    comments=extract_comments(row),
                )
                for c in result.comments:
                    binary_true.append(c.label)
                    binary_pred.append(c.prediction)
                    binary_prob.append(c.p_yes)
            else:
                options = extract_mcq_options(row)
                if not options:
                    LOG.warning("Skipping MCQ row %s with no options.", extract_post_id(row))
                    continue
                gold_idx = extract_mcq_gold_index(row)
                result = await pipeline.run_instance(
                    post_id=extract_post_id(row),
                    post=extract_post(row),
                    passages=extract_passages(row),
                    mcq_options=options,
                    mcq_gold_index=gold_idx,
                    mcq_options_block=extract_mcq_options_block(row),
                )
                if result.mcq is not None and gold_idx is not None:
                    mcq_true.append(gold_idx)
                    mcq_pred.append(result.mcq.predicted_index)

            fout.write(json.dumps(result.to_dict(), ensure_ascii=False) + "\n")

    if task_type == "binary" and binary_true:
        f1 = binary_f1(binary_true, binary_pred)
        auc = auc_roc(binary_true, binary_prob)
        LOG.info("Aggregate — F1: %.4f | AUC: %.4f | n=%d", f1, auc, len(binary_true))
    elif task_type == "mcq" and mcq_true:
        acc = accuracy(mcq_true, mcq_pred)
        LOG.info("Aggregate — Accuracy: %.4f | n=%d", acc, len(mcq_true))
    else:
        raise SystemExit(
            f"No rows evaluated for task_type={task_type!r} on {dataset_name}:{args.split}. "
            "Check that the config's task_type matches the dataset: binary for CMV/PRISM, "
            "mcq for OpinionQA. Example configs live in configs/inference/."
        )


def main() -> None:
    asyncio.run(main_async())


if __name__ == "__main__":
    main()
