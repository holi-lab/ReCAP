# Reproducing the Paper

All commands assume you are at the repo root with the package installed
(`pip install -e .`) and with your `.env` filled in (OpenRouter / OpenAI /
HuggingFace tokens — see `.env.example`).

The raw CMV / OpinionQA / PRISM splits are published on HuggingFace Hub at
[`holi-lab/ReCAP_datatset`](https://huggingface.co/datasets/holi-lab/ReCAP_datatset)
and loaded on demand by `recap.data.load_raw_split`. The record-level
persuasion utility scores and QG candidates used for training are produced
locally by the scripts below (§"Training end-to-end"); rerun them any time
you want to target a new predictor.

## End-to-end evaluation (Tables 2, 4)

### CMV (Table 2 — F1 / AUC across three predictors)

```bash
# Llama-3.1-8B-Instruct predictor on CMV:
python scripts/run_pipeline.py \
    --config configs/inference/pipeline_llama8b.yaml \
    --dataset cmv --split test \
    --output outputs/cmv_test_llama8b.jsonl
python scripts/eval_end_to_end.py --predictions outputs/cmv_test_llama8b.jsonl

# Swap the config for Llama-3.3-70B-Instruct or GPT-4o-mini:
python scripts/run_pipeline.py \
    --config configs/inference/pipeline_llama70b.yaml \
    --dataset cmv --split test \
    --output outputs/cmv_test_llama70b.jsonl
python scripts/run_pipeline.py \
    --config configs/inference/pipeline_gpt4o_mini.yaml \
    --dataset cmv --split test \
    --output outputs/cmv_test_gpt4o_mini.jsonl
```

### PRISM (Table 4 — F1, §4.3 Generalization)

PRISM keeps the CMV pipeline (binary yes/no) but swaps in the PRISM-specific
profiler + predictor prompts.

```bash
python scripts/run_pipeline.py \
    --config configs/inference/pipeline_llama8b_prism.yaml \
    --dataset prism --split test \
    --output outputs/prism_test_llama8b.jsonl
python scripts/eval_end_to_end.py --predictions outputs/prism_test_llama8b.jsonl
```

### OpinionQA (Table 4 — Accuracy, §4.3)

OpinionQA uses a multiple-choice predictor head: the model emits a single
digit ``1..N`` for the option it would choose, and the aggregate metric is
per-post accuracy against the gold option. ``task_type: mcq`` in the config
activates this path.

```bash
python scripts/run_pipeline.py \
    --config configs/inference/pipeline_llama8b_opinionqa.yaml \
    --dataset opinionqa --split test \
    --output outputs/opinionqa_test_llama8b.jsonl
python scripts/eval_end_to_end.py --predictions outputs/opinionqa_test_llama8b.jsonl
```

## Retrieval quality (Table 1 CMV, Table 5 PRISM / OpinionQA)

Requires a utility-scored JSONL with a precomputed retrieval query per row
(output of step (4) in training with `--pick-best`).

```bash
# CMV (Table 1):
python scripts/eval_retrieval.py \
    --input data/cmv/val_qg_candidates.jsonl \
    --strategies random,bm25,bge,ours \
    --k 5

# PRISM / OpinionQA (Table 5): run steps (0)-(4) of training on the target
# dataset's val split first, then point eval_retrieval at the resulting
# `val_qg_candidates.jsonl`.
python scripts/eval_retrieval.py \
    --input data/prism/val_qg_candidates.jsonl --k 5
python scripts/eval_retrieval.py \
    --input data/opinionqa/val_qg_candidates.jsonl --k 5
```

`random` is averaged over `--num-random-runs` (default 10); `bm25` / `bge`
use the raw post as the query; `ours` uses the `retrieval_query` field on each
row (override with `--query-field`).

## Retriever × profiler grid (Table 3)

Edit `configs/inference/grid_table3.yaml` so each retriever / profiler entry
points at your trained checkpoint (leave ``BAAI/bge-m3`` / base model paths
for the untuned baselines), then:

```bash
python scripts/eval_grid.py \
    --grid configs/inference/grid_table3.yaml \
    --dataset cmv --split test \
    --output-dir outputs/eval_grid
```

Writes one prediction JSONL per cell under
``outputs/eval_grid/<predictor>/<retriever>__<profiler>.jsonl`` and a
``summary.csv`` with F1 / AUC per cell.

## Dataset statistics (Table 8)

```bash
python scripts/prepare_cmv.py --report-stats
```

## Training end-to-end

A fresh training run for a **new predictor** (e.g. Qwen / Mistral / a newer
OpenAI model) goes through seven steps. Steps (1)–(3) and (7) stay constant
across predictors — only the scores in (1) and the thresholds in (5) change
per predictor.

The same seven steps work for **CMV / PRISM / OpinionQA**. The only
dataset-specific knobs are:

- the inference config and prompts (per-dataset YAMLs already ship in
  `configs/inference/`),
- the `--dataset` flag on `generate_qg_candidates.py` so the right QG prompt
  pair is loaded (§4.3 uses dataset-specific Stage-1 / Stage-2 prompts),
- `--task-type` on `score_utility.py` / `build_profile_preferences.py` which
  defaults to ``auto`` (binary for CMV / PRISM, mcq for OpinionQA — detected
  from each row's shape).

```bash
DATASET=cmv  # or prism | opinionqa

# (0) Materialize raw splits locally so the training pipeline can stream them.
python scripts/prepare_cmv.py --dataset $DATASET --splits train,val,test

# (1) Score per-record persuasion utility (§3.3.2). ~1.4B predictor tokens on CMV.
python scripts/score_utility.py \
    --input data/$DATASET/train.jsonl \
    --output data/$DATASET/train_utility.jsonl \
    --config configs/train/bootstrap_profiler_$DATASET.yaml \
    --groupings-per-entry 3 --samples-per-grouping 3

# (2) Profiler DPO pair construction (§3.3.1, Appendix C.1).
python scripts/build_profile_preferences.py \
    --input data/$DATASET/train_utility.jsonl \
    --output data/$DATASET/profiler_dpo_train.jsonl \
    --config configs/train/bootstrap_profiler_$DATASET.yaml \
    --groupings-per-entry 10 --num-candidates 16 --top-k 4 --margin 0.05

# (3) Profiler training (LoRA, paper Table 9 defaults).
#     Swap the --prompt for the dataset's profiler prompt
#     (e.g. recap/profiler/prompts/profile_generation_opinionqa.yaml).
python scripts/train_profiler.py \
    --data data/$DATASET/profiler_dpo_train.jsonl \
    --prompt recap/profiler/prompts/profile_generation.yaml \
    --output-dir outputs/profiler-dpo-llama8b

# (4) Generate QG training candidates (Appendix D.2-D.3).
#     --dataset picks the QG prompt pair (CMV / PRISM / OpinionQA).
#     --pick-best writes `retrieval_query` = argmax NDCG@k candidate, which is
#     the input step (7) consumes.
python scripts/generate_qg_candidates.py \
    --input data/$DATASET/train_utility.jsonl \
    --output data/$DATASET/train_qg_candidates.jsonl \
    --config configs/train/qg_candidates.yaml \
    --dataset $DATASET \
    --num-candidates 16 --stage2-temperature 0.8 \
    --pick-best

# (5) QG pair construction (Appendix D.4, per-predictor thresholds from Table 10).
#     Llama-3.1-8B  : --pos-threshold 0.65 --neg-threshold 0.55  --max-pairs-per-post 8
#     Llama-3.3-70B : --pos-threshold 0.75 --neg-threshold 0.65  --max-pairs-per-post 8
#     GPT-4o-mini   : --pos-threshold 0.55 --neg-threshold 0.45  --max-pairs-per-post 10
python scripts/build_query_preferences.py \
    --input data/$DATASET/train_qg_candidates.jsonl \
    --output data/$DATASET/qg_stage2_dpo_train.jsonl \
    --mode stage2 \
    --pos-threshold 0.65 --neg-threshold 0.55 --margin 0.10 --max-pairs-per-post 8

# (6) QG training (paper Table 11 defaults).
python scripts/train_query_generator.py --stage stage2 \
    --data data/$DATASET/qg_stage2_dpo_train.jsonl \
    --output-dir outputs/qg-stage2-llama8b --beta 0.3

# (7) BGE-M3 retriever fine-tuning (MNRL, top-5 F1-scored positives per post).
python scripts/train_retriever.py \
    --data data/$DATASET/train_qg_candidates.jsonl \
    --output-dir outputs/bge-m3-tuned
```

After step (7), point `retriever.model_name_or_path` in the target dataset's
`configs/inference/pipeline_*.yaml` at the fine-tuned checkpoint.

### Porting to a new predictor — quickstart checklist

1. Copy `configs/train/bootstrap_profiler_$DATASET.yaml` → `configs/train/bootstrap_<predictor>.yaml` and swap `predictor.model`.
2. Copy the relevant inference config (`pipeline_llama8b.yaml` /
   `pipeline_llama8b_prism.yaml` / `pipeline_llama8b_opinionqa.yaml`) →
   `pipeline_<predictor>.yaml` and swap `predictor.model`.
3. Run steps (1)–(7) above, with the new configs and per-predictor thresholds.
4. Evaluate end-to-end with `scripts/run_pipeline.py --config configs/inference/pipeline_<predictor>.yaml`.
