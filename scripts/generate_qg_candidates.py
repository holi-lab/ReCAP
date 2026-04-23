#!/usr/bin/env python
"""CLI: generate Query-Generator training candidates (stage-1 question + 16
stage-2 candidates + NDCG@5 scores).

Run this after ``score_utility.py`` (which produces the per-passage utility
scores) and before ``build_query_preferences.py``.

Example:
    python scripts/generate_qg_candidates.py \
        --input data/cmv/train_utility.jsonl \
        --output data/cmv/train_qg_candidates.jsonl \
        --config configs/train/qg_candidates.yaml
"""
from recap.bootstrap.qg_candidates import main

if __name__ == "__main__":
    main()
