#!/usr/bin/env python
"""CLI entry point for BGE-M3 retriever fine-tuning.

Example:
    python scripts/train_retriever.py \
        --data data/cmv/retriever_train.jsonl \
        --query-key retrieval_query \
        --output-dir outputs/bge-m3-tuned
"""
from recap.training.retriever_finetune import main

if __name__ == "__main__":
    main()
