#!/usr/bin/env python
"""Reproduce Table 3 (§4.2) — retriever × profiler grid under each predictor.

Takes a grid YAML that enumerates which retrievers and profilers to combine
under which predictors, then runs the full inference pipeline for every cell
and aggregates F1 / AUC per cell.

Grid YAML schema
----------------

    base_config: configs/inference/pipeline_llama8b.yaml
    predictors:
      - name: llama-3.1-8b-instruct
        model: meta-llama/llama-3.1-8b-instruct
      - name: llama-3.3-70b-instruct
        model: meta-llama/llama-3.3-70b-instruct
      - name: gpt-4o-mini
        model: openai/gpt-4o-mini
    retrievers:
      - name: bge-base
        model_name_or_path: BAAI/bge-m3
      - name: ours
        model_name_or_path: outputs/bge-m3-tuned
    profilers:
      - name: demographic
        prompt: baselines/demographic/prompts/demographic_prompt.yaml
      - name: ours
        prompt: recap/profiler/prompts/profile_generation.yaml
        model: outputs/profiler-dpo-llama8b

Each retriever / profiler entry is merged into the base inference config;
fields not set in the entry inherit from base_config.

Emits one prediction JSONL per cell plus a ``summary.csv`` with F1 / AUC.
"""
from __future__ import annotations

import argparse
import asyncio
import copy
import csv
import itertools
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List

from recap.data import (
    extract_comments,
    extract_passages,
    extract_post,
    extract_post_id,
    load_raw_split,
)
from recap.pipeline.inference import build_pipeline_from_config
from recap.pipeline.metrics import auc_roc, binary_f1
from recap.utils.io import load_yaml

LOG = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Retriever × profiler × predictor grid runner.")
    parser.add_argument("--grid", type=Path, required=True,
                        help="Grid YAML — see module docstring.")
    parser.add_argument("--dataset", choices=["cmv", "opinionqa", "prism"], default="cmv")
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/eval_grid"))
    return parser.parse_args()


def _deep_merge(base: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _apply_cell(
    base_config: Dict[str, Any],
    predictor_cfg: Dict[str, Any],
    retriever_cfg: Dict[str, Any],
    profiler_cfg: Dict[str, Any],
) -> Dict[str, Any]:
    cfg = copy.deepcopy(base_config)
    cfg["predictor"]["model"] = predictor_cfg["model"]
    cfg["retriever"] = _deep_merge(
        cfg.get("retriever", {}),
        {k: v for k, v in retriever_cfg.items() if k != "name"},
    )
    cfg["profiler"] = _deep_merge(
        cfg.get("profiler", {}),
        {k: v for k, v in profiler_cfg.items() if k != "name"},
    )
    return cfg


async def _run_cell(pipeline, rows):
    y_true: List[int] = []
    y_pred: List[int] = []
    y_prob: List[float] = []
    records: List[Dict[str, Any]] = []
    for row in rows:
        result = await pipeline.run_instance(
            post_id=extract_post_id(row),
            post=extract_post(row),
            passages=extract_passages(row),
            comments=extract_comments(row),
        )
        records.append(result.to_dict())
        for c in result.comments:
            y_true.append(c.label)
            y_pred.append(c.prediction)
            y_prob.append(c.p_yes)
    return records, y_true, y_pred, y_prob


async def main_async() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

    grid = load_yaml(args.grid)
    base_config = load_yaml(grid["base_config"])
    predictors = grid["predictors"]
    retrievers = grid["retrievers"]
    profilers = grid["profilers"]

    dataset = load_raw_split(args.dataset, args.split)
    rows = list(dataset)
    if args.limit:
        rows = rows[: args.limit]

    total_cells = len(predictors) * len(retrievers) * len(profilers)
    LOG.info("Grid: %d predictors × %d retrievers × %d profilers = %d cells on %d rows",
             len(predictors), len(retrievers), len(profilers), total_cells, len(rows))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary: List[Dict[str, Any]] = []

    for pred_cfg, ret_cfg, prof_cfg in itertools.product(predictors, retrievers, profilers):
        cell_name = f"{ret_cfg['name']}__{prof_cfg['name']}"
        pred_dir = args.output_dir / pred_cfg["name"]
        pred_dir.mkdir(parents=True, exist_ok=True)
        out_file = pred_dir / f"{cell_name}.jsonl"
        LOG.info("cell: predictor=%s retriever=%s profiler=%s",
                 pred_cfg["name"], ret_cfg["name"], prof_cfg["name"])

        cell_config = _apply_cell(base_config, pred_cfg, ret_cfg, prof_cfg)
        pipeline = build_pipeline_from_config(cell_config)
        records, y_true, y_pred, y_prob = await _run_cell(pipeline, rows)

        with out_file.open("w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        summary.append({
            "predictor": pred_cfg["name"],
            "retriever": ret_cfg["name"],
            "profiler": prof_cfg["name"],
            "n": len(y_true),
            "f1": round(binary_f1(y_true, y_pred), 4) if y_true else 0.0,
            "auc": round(auc_roc(y_true, y_prob), 4) if y_true else 0.5,
        })

    fieldnames = ["predictor", "retriever", "profiler", "n", "f1", "auc"]
    stdout_writer = csv.DictWriter(sys.stdout, fieldnames=fieldnames)
    stdout_writer.writeheader()
    for row in summary:
        stdout_writer.writerow(row)

    with (args.output_dir / "summary.csv").open("w", encoding="utf-8", newline="") as f:
        csv_writer = csv.DictWriter(f, fieldnames=fieldnames)
        csv_writer.writeheader()
        csv_writer.writerows(summary)


def main() -> None:
    asyncio.run(main_async())


if __name__ == "__main__":
    main()
