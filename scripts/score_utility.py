#!/usr/bin/env python
"""CLI entry point for record-level persuasion utility scoring (§3.3.2).

Example:
    python scripts/score_utility.py \
        --input data/cmv/train.jsonl \
        --output data/cmv/train_utility.jsonl \
        --config configs/train/bootstrap_profiler_cmv.yaml
"""
from recap.training.utility_scoring import main

if __name__ == "__main__":
    main()
