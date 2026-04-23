#!/usr/bin/env python
"""CLI entry point for Query Generator DPO training. Paper Table 11 defaults.

Train each stage separately:
    python scripts/train_query_generator.py --stage stage1 \
        --data data/cmv/qg_stage1_dpo_train.jsonl \
        --output-dir outputs/qg-stage1-llama8b

    python scripts/train_query_generator.py --stage stage2 \
        --data data/cmv/qg_stage2_dpo_train.jsonl \
        --output-dir outputs/qg-stage2-llama8b
"""
from recap.training.query_generator_dpo import main

if __name__ == "__main__":
    main()
