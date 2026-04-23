#!/usr/bin/env python
"""CLI entry point for Profiler DPO training. Paper Table 9 defaults.

Example:
    python scripts/train_profiler.py \
        --data data/cmv/profiler_dpo_train.jsonl \
        --prompt recap/profiler/prompts/profile_generation.yaml \
        --output-dir outputs/profiler-dpo-llama8b
"""
from recap.training.profiler_dpo import main

if __name__ == "__main__":
    main()
