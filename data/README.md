# `data/`

This folder is a local workspace for dataset files. Everything except this
README is `.gitignore`d.

## Preferred path — download from HuggingFace Hub

The official release lives at
[`holi-lab/ReCAP_datatset`](https://huggingface.co/datasets/holi-lab/ReCAP_datatset).

```bash
# Raw CMV splits:
python scripts/prepare_cmv.py --output-dir data/cmv --report-stats
```

Or load programmatically:

```python
from recap.data import load_raw_split

cmv_test = load_raw_split("cmv", "test")
```

## Layout used by the code

```
data/
├── cmv/        {train,val,test}.jsonl
├── opinionqa/  {train,val,test}.jsonl
└── prism/      {train,val,test}.jsonl
```

`scripts/prepare_cmv.py` writes JSONL via `datasets.Dataset.to_json`. Training
artifacts produced by `scripts/score_utility.py` /
`scripts/build_profile_preferences.py` / `scripts/generate_qg_candidates.py`
land alongside the raw splits (e.g. `data/cmv/train_utility.jsonl`).

## Re-building from raw Reddit dumps

The `scripts/prepare_cmv.py` helper currently pulls the filtered splits from
HF. See `docs/data.md` for the full multi-stage filtering recipe (Appendix A
of the paper) if you want to reconstruct splits from a fresh Pushshift dump.
