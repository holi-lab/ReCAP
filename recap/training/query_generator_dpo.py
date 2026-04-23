"""DPO + LoRA training for the Query Generator.

Trains two stages independently:
    - ``stage1`` — user-focused question generator (Appendix D.6, prompt: user_focused_question.yaml).
    - ``stage2`` — post-contextualized retrieval query (Appendix D.6, prompt: post_contextualized_query.yaml).

Paper Table 11 defaults:

    Base model      Llama-3.1-8B-Instruct
    LoRA rank r     16
    LoRA alpha α    32
    Learning rate   2e-5
    Max epochs      3
    Beta (β)        0.3  (Llama-8B/70B predictors) | 0.1 (GPT-4o-mini predictor)

Input JSONL (one DPO pair per row, produced by
``recap.bootstrap.query_preferences``):

    {
      "system": "...",
      "prompt": "...",
      "chosen": "...",
      "rejected": "..."
    }
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

LOG = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DPO training for the Query Generator.")
    parser.add_argument("--stage", choices=["stage1", "stage2"], required=True)
    parser.add_argument("--data", type=Path, required=True,
                        help="DPO JSONL produced by recap.bootstrap.query_preferences.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--base-model", type=str, default="meta-llama/Llama-3.1-8B-Instruct")
    # Paper Table 11 defaults:
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--beta", type=float, default=0.3,
                        help="DPO beta. Paper uses 0.3 for Llama predictors and 0.1 for GPT-4o-mini.")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=7000)
    parser.add_argument("--max-prompt-length", type=int, default=6400)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--target-modules", type=str,
                        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--resume-from-checkpoint", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from trl import DPOConfig, DPOTrainer

    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        dtype=torch.bfloat16,
        device_map="auto",
    )

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[m.strip() for m in args.target_modules.split(",") if m.strip()],
    )

    raw = load_dataset("json", data_files=str(args.data), split="train")

    def _process(example):
        messages = [
            {"role": "system", "content": example["system"]},
            {"role": "user", "content": example["prompt"]},
        ]
        return {
            "prompt": tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            ),
            "chosen": example["chosen"] + tokenizer.eos_token,
            "rejected": example["rejected"] + tokenizer.eos_token,
        }

    dataset = raw.map(_process)

    training_args = DPOConfig(
        output_dir=str(args.output_dir),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        save_strategy="epoch",
        logging_steps=args.logging_steps,
        bf16=True,
        gradient_checkpointing=True,
        beta=args.beta,
        max_prompt_length=args.max_prompt_length,
        max_length=args.max_length,
        remove_unused_columns=False,
        report_to="none",
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=lora_cfg,
    )

    LOG.info("Starting QG DPO (%s): lr=%g, beta=%g, epochs=%d",
             args.stage, args.lr, args.beta, args.epochs)
    if args.resume_from_checkpoint is not None:
        trainer.train(resume_from_checkpoint=str(args.resume_from_checkpoint))
    else:
        trainer.train()
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))


if __name__ == "__main__":
    main()
