# Baselines

Each subdirectory is a self-contained implementation of a user-profiling or
retrieval baseline evaluated in the paper. They share `recap.predictor` for
the final view-change prediction; the only thing that differs is how the user
profile / retrieved context is constructed.

| Folder          | Paper baseline                              | Reference                  |
| --------------- | ------------------------------------------- | -------------------------- |
| `pag/`          | PAG — retrieval + per-record summarization  | Richardson et al. 2023     |
| `hsumm/`        | HSUMM — hierarchical history summarization  | Zhong et al. 2024          |
| `recursumm/`    | RECURSUMM — recursive profile summarization | Wang et al. 2025           |
| `hyde/`         | HyDE retrieval query baseline               | Gao et al. 2023            |
| `demographic/`  | Demographic profiling baseline              | Hackenburg et al. 2025; Salvi et al. 2024 |

Each baseline exposes a `run.py` with `--help` that reads the same raw
dataset JSONL used by `scripts/run_pipeline.py` and writes per-post profiles
in a JSONL with an added `profile` field, consumable by the main predictor.

## Running each baseline

All five use `--data <in.jsonl>` / `--output <out.jsonl>` and write each
post's generated profile to a `profile` key in the output row. Pipe the
result into `scripts/run_pipeline.py --precomputed-profiles …` (or swap the
`profiler.prompt` in your inference config to a no-op) to produce predictions
for Table 3.

```bash
# PAG (OpenRouter Llama by default; pass --backend local for vLLM)
python -m baselines.pag.run \
    --data data/cmv/test.jsonl \
    --output outputs/cmv_pag.jsonl

# HSUMM (local vLLM only — needs a GPU)
python -m baselines.hsumm.run \
    --data data/cmv/test.jsonl \
    --output outputs/cmv_hsumm.jsonl

# RECURSUMM (local vLLM)
python -m baselines.recursumm.run \
    --data data/cmv/test.jsonl \
    --output outputs/cmv_recursumm.jsonl

# HyDE — retrieval baseline. Produces `selected_passages` only; pipe
# through one of the profiler baselines (e.g. demographic) for profile.
python -m baselines.hyde.run \
    --data data/cmv/test.jsonl \
    --output outputs/cmv_hyde_retrieval.jsonl \
    --retrieval-method bge

# Demographic (accepts any row schema with `selected_passages` already filled)
python -m baselines.demographic.run \
    --data outputs/cmv_hyde_retrieval.jsonl \
    --output outputs/cmv_demographic.jsonl
```

All scripts use argparse — run with `--help` to see every option. No
hardcoded paths; prompt YAMLs are resolved relative to each baseline's
folder.
