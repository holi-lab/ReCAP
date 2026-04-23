"""DPO + LoRA training for the Profiler.

Paper Table 9 defaults:

    Base model          Llama-3.1-8B-Instruct
    LoRA rank (r)       32
    LoRA alpha (α)      64
    Optimizer           AdamW
    Learning rate       5e-7
    LR scheduler        Linear
    Warmup ratio        0.05
    Batch size          64 (per-device × grad-accum)
    Beta (β)            0.1
    Epochs              3
    Max sequence length 16384

Input JSONL (one row per grouping × positive profile, produced by
``recap.bootstrap.profile_preferences``):

    {
      "post": "...",
      "grouping_passages": ["...", "...", ...],   # the exact 5 records the
                                                  # candidates were generated from
      "best_profile": "...",
      "negative_profiles": [{"profile": "..."}, ...]
    }
"""
from __future__ import annotations

import argparse
import hashlib
import logging
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

LOG = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DPO training for the Profiler.")
    parser.add_argument("--data", type=Path, required=True,
                        help="JSONL file produced by recap.bootstrap.profile_preferences.")
    parser.add_argument("--prompt", type=Path, required=True,
                        help="Profiler prompt YAML (recap/profiler/prompts/profile_generation.yaml).")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--base-model", type=str, default="meta-llama/Llama-3.1-8B-Instruct")
    # Paper Table 9 defaults:
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--lr", type=float, default=5e-7)
    parser.add_argument("--batch-size", type=int, default=1, help="Per-device batch.")
    parser.add_argument("--grad-accum", type=int, default=64)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--max-length", type=int, default=16384)
    parser.add_argument("--max-prompt-length", type=int, default=14000)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--target-modules", type=str,
                        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
    parser.add_argument("--max-passages", type=int, default=5)
    parser.add_argument("--negatives-per-prompt", type=int, default=None,
                        help="Optional cap on negatives per prompt (default: use all).")
    parser.add_argument("--negatives-sample-seed", type=int, default=42)
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Debug cap on total pairs.")
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-steps", type=int, default=500)
    parser.add_argument("--save-total-limit", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume-from-checkpoint", type=Path, default=None)
    parser.add_argument("--max-steps", type=int, default=-1,
                        help="If >0, cap training at this many steps (smoke tests).")
    parser.add_argument("--no-flash", action="store_true",
                        help="Disable flash attention even if installed.")
    parser.add_argument("--no-gradient-checkpointing", dest="gradient_checkpointing",
                        action="store_false", default=True)
    return parser.parse_args()


def _stable_u32(text: str) -> int:
    digest = hashlib.md5(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little", signed=False)


def _select_passages(entry: Dict, max_passages: int) -> List[str]:
    """Return the exact passages the profile was generated under.

    Post-refactor, ``recap.bootstrap.profile_preferences`` writes
    ``grouping_passages`` — the same 5 records that produced the candidate
    profile pool — so the DPO trainer replays the original prompt context
    and the preference signal stays faithful to the bootstrap stage.
    """
    grouping = entry.get("grouping_passages")
    if grouping:
        texts = [t.strip() for t in grouping if isinstance(t, str) and t.strip()]
        if not texts:
            raise ValueError(f"Entry has empty grouping_passages: {entry.get('post_id')}")
        return texts[:max_passages]

    # Legacy fallback for older preference files that stored the full history
    # plus utility scores (``passage_f1_scores_w_profiles_w_post``); reselect
    # the top-K by score. New bootstrap runs never hit this branch.
    passages = entry.get("passages") or []
    if not passages:
        raise ValueError(
            f"Entry {entry.get('post_id')} has neither `grouping_passages` nor "
            "`passages`. Re-run `scripts/build_profile_preferences.py`."
        )
    score_map = entry.get("passage_f1_scores_w_profiles_w_post") or {}
    idx_to_text: Dict[int, str] = {}
    for fallback, p in enumerate(passages):
        body = (p.get("body") or p.get("passage") or "").strip()
        if not body:
            continue
        try:
            key = int(p.get("passage_idx", fallback))
        except (TypeError, ValueError):
            key = fallback
        idx_to_text[key] = body

    ranked: List[Tuple[float, int, str]] = []
    for idx_str, score in score_map.items():
        try:
            idx = int(idx_str)
            score_val = float(score)
        except (TypeError, ValueError):
            continue
        text = idx_to_text.get(idx)
        if text:
            ranked.append((score_val, idx, text))
    ranked.sort(key=lambda item: item[0], reverse=True)
    selected = [text for _, _, text in ranked[:max_passages]]
    if len(selected) < max_passages:
        for p in passages:
            body = (p.get("body") or p.get("passage") or "").strip()
            if body and body not in selected:
                selected.append(body)
                if len(selected) >= max_passages:
                    break
    if not selected:
        raise ValueError(f"No passages selected for entry: {entry.get('post_id')}")
    return selected[:max_passages]


def _build_prompt_text(entry: Dict, tokenizer, prompt_template, max_passages: int) -> str:
    post = (entry.get("post") or "").strip()
    if not post:
        raise ValueError(f"Entry missing post: {entry.get('post_id')}")
    from recap.utils.prompts import format_passages

    passages = _select_passages(entry, max_passages)
    rendered_passages = format_passages(passages)
    messages = prompt_template.as_chat(passages=rendered_passages, post=post)
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def build_dpo_dataset(
    rows: Sequence[Dict],
    tokenizer,
    prompt_template,
    *,
    max_passages: int,
    negatives_per_prompt: Optional[int],
    negatives_sample_seed: int,
    max_samples: Optional[int],
):
    from datasets import Dataset

    samples: List[Dict[str, str]] = []
    for entry in rows:
        prompt_text = _build_prompt_text(entry, tokenizer, prompt_template, max_passages)
        chosen = (entry.get("best_profile") or "").strip()
        negatives = entry.get("negative_profiles") or []
        if not chosen or not negatives:
            continue

        selected_negatives = negatives
        if negatives_per_prompt is not None and len(negatives) > negatives_per_prompt:
            entry_id = f"{entry.get('post_id', '')}:{entry.get('grouping_idx', '')}"
            rng = random.Random(negatives_sample_seed ^ _stable_u32(entry_id))
            selected_negatives = rng.sample(negatives, k=negatives_per_prompt)

        for neg in selected_negatives:
            rejected = (neg.get("profile") or "").strip()
            if not rejected:
                continue
            samples.append({"prompt": prompt_text, "chosen": chosen, "rejected": rejected})
            if max_samples is not None and len(samples) >= max_samples:
                break
        if max_samples is not None and len(samples) >= max_samples:
            break

    if not samples:
        raise ValueError("No DPO pairs constructed.")
    LOG.info("Built %d DPO preference pairs", len(samples))
    return Dataset.from_list(samples)


def _resolve_attn_impl(no_flash: bool) -> Optional[str]:
    if no_flash:
        return None
    import importlib.util

    if importlib.util.find_spec("flash_attn") is None:
        LOG.warning("FlashAttention not installed; using standard attention.")
        return None
    return "flash_attention_2"


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from trl import DPOConfig, DPOTrainer

    from recap.utils.io import read_jsonl
    from recap.utils.prompts import load_prompt

    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    prompt_template = load_prompt(args.prompt)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    attn = _resolve_attn_impl(args.no_flash)
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        dtype=torch.bfloat16,
        attn_implementation=attn,
    )
    model.config.use_cache = False
    if args.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[m.strip() for m in args.target_modules.split(",") if m.strip()],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    rows = read_jsonl(args.data)
    train_dataset = build_dpo_dataset(
        rows,
        tokenizer,
        prompt_template,
        max_passages=args.max_passages,
        negatives_per_prompt=args.negatives_per_prompt,
        negatives_sample_seed=args.negatives_sample_seed,
        max_samples=args.max_samples,
    )

    dpo_args = DPOConfig(
        output_dir=str(args.output_dir),
        beta=args.beta,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="linear",
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        logging_steps=args.logging_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        max_length=args.max_length,
        max_prompt_length=args.max_prompt_length,
        bf16=True,
        remove_unused_columns=False,
        report_to="none",
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=dpo_args,
        train_dataset=train_dataset,
        processing_class=tokenizer,
    )

    LOG.info("Starting DPO training: %d pairs, %.1f epochs, lr=%g, beta=%g",
             len(train_dataset), args.epochs, args.lr, args.beta)
    if args.resume_from_checkpoint is not None:
        trainer.train(resume_from_checkpoint=str(args.resume_from_checkpoint))
    else:
        trainer.train()
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))


if __name__ == "__main__":
    main()
