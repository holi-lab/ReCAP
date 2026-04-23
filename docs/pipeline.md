# Pipeline Walkthrough (Figure 2)

The ReCAP framework has three inference stages and three training stages.
This document walks through both, with pointers to the code.

## Inference (Figure 2a-c)

### (a) Retrieval

Given a post `x`, generate a retrieval query `q = QG(x)` using the trained
Query Generator (two-stage — see [`recap/query_generator/generator.py`](../recap/query_generator/generator.py)).
Then retrieve the top-`k=5` user records from the candidate pool using the
fine-tuned BGE-M3 retriever:

```python
from recap.query_generator import create_query_generator
from recap.retrieval import BGERetriever

qg = create_query_generator("openrouter", "meta-llama/llama-3.1-8b-instruct")
query = (await qg.generate(post=post)).retrieval_query

retriever = BGERetriever("path/to/bge-m3-tuned")
hits = retriever.rank(query, user_passages, top_k=5)
```

### (b) Profiling

Summarize the retrieved records into a compact textual profile, conditioned
on the current post:

```python
from recap.profiler import create_profiler
profiler = create_profiler("openrouter", "meta-llama/llama-3.1-8b-instruct")
profile = await profiler.generate(
    "recap/profiler/prompts/profile_generation.yaml",
    passages=[h.passage for h in hits],
    post=post,
)
```

### (c) View-change prediction

For each candidate comment `c`, predict whether it changes the user's view
using the predictor conditioned on the profile:

```python
from recap.predictor import create_predictor
predictor = create_predictor("openrouter", "meta-llama/llama-3.1-8b-instruct")
probs = await predictor.get_probs(
    "recap/predictor/prompts/with_profile.yaml",
    user_profile=profile, post=post, comment=c,
)  # → np.ndarray([P(no), P(yes)])
```

Putting it together, `recap.pipeline.inference.Pipeline` wires the three
stages with shared config and produces per-comment predictions.

## Training (Figure 2d-f)

Training is a three-stage process:

### (d) Profiler training

Sample 16 candidate profiles per post (temperature schedule 0.8–1.1), score
each with the predictor's binary F1, then build DPO preference pairs between
the top-4 and bottom-4 profiles with a minimum utility margin of δ=0.05
(Appendix C.1). Train via LoRA-DPO on Llama-3.1-8B-Instruct — paper Table 9
defaults are hard-coded as argparse defaults in
[`recap/training/profiler_dpo.py`](../recap/training/profiler_dpo.py); override
any of them with CLI flags (e.g. `--lr 5e-7 --beta 0.1 --lora-r 32`).

### (e) Record-level persuasion utility scoring

For each post, generate m=3 random partitions of the user records into
groups of five; for each group sample 3 profiles at T=0.7; score each
profile by its binary F1 across the post's preferred / dispreferred
responses; then average the F1 across all profiles containing each record. The resulting
per-record score is the *persuasion utility* that supervises the Query
Generator (§3.3.2). Lives in
[`recap/training/utility_scoring.py`](../recap/training/utility_scoring.py).

### (f) Query generator training

For each post, sample 16 stage-2 candidate queries at T=0.8, retrieve top-5
records per candidate using BGE-M3, and score each candidate by NDCG@5
against the utility scores. Build DPO pairs with per-predictor thresholds
(Table 10) and a minimum margin of 0.10, then train via LoRA-DPO — paper
Table 11 defaults are hard-coded in
[`recap/training/query_generator_dpo.py`](../recap/training/query_generator_dpo.py).

## Hyperparameter provenance

- Profiler DPO (Table 9): argparse defaults in `recap/training/profiler_dpo.py`.
- QG DPO (Table 11): argparse defaults in `recap/training/query_generator_dpo.py`.
- Per-predictor pair-construction thresholds (Table 10): passed as
  `--pos-threshold` / `--neg-threshold` to
  `scripts/build_query_preferences.py`. See
  [`docs/reproducing_results.md`](reproducing_results.md) for predictor-specific values.
- Retriever fine-tune (MNRL): defaults in `recap/training/retriever_finetune.py`.
- QG candidate generation + predictor-F1 scoring call shapes: YAML-driven via
  `configs/train/qg_candidates.yaml` and `configs/train/bootstrap_profiler_{cmv,opinionqa,prism}.yaml`
  respectively (these are the configs actually consumed by `--config`).
