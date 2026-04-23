"""HuggingFace dataset loaders for ``holi-lab/ReCAP_datatset``.

Layout (see https://huggingface.co/datasets/holi-lab/ReCAP_datatset):

    CMV/        { train, validation, test }
    OpinionQA/  { train, validation, test }
    PRISM/      { train, validation, test }

Raw CMV / PRISM rows carry::

    post_id (str), user_id (str), post (str),
    user_history      : list[{body, created_utc, type}]
    preferred_responses    : list[str]   # delta-awarded comments
    dispreferred_responses : list[str]   # non-delta comments
    (PRISM additionally has response metadata fields)

Raw OpinionQA rows carry the multi-choice survey variant::

    sample_id, user_id,
    target       : {qid, wave, key, question, options, answer}
    user_history : list[{wave, key, question, answer}]

Only the *raw* splits ship on the Hub. The bootstrapped data used to supervise
the profiler, query generator, and retriever (record-level persuasion utility,
profiler preference pairs, QG candidates) is produced locally with
``scripts/score_utility.py`` → ``scripts/build_profile_preferences.py`` →
``scripts/generate_qg_candidates.py`` — the recipe is documented in
``docs/reproducing_results.md``.
"""
from __future__ import annotations

from typing import Optional

HF_DATASET_REPO = "holi-lab/ReCAP_datatset"

_SUBSETS = {"cmv": "CMV", "opinionqa": "OpinionQA", "prism": "PRISM"}
_SPLIT_ALIASES = {"val": "validation", "validation": "validation",
                  "train": "train", "test": "test"}


def _resolve_subset(name: str) -> str:
    key = name.strip().lower()
    if key not in _SUBSETS:
        raise ValueError(
            f"Unknown dataset {name!r}. Expected one of {sorted(_SUBSETS)}."
        )
    return _SUBSETS[key]


def _resolve_split(name: str) -> str:
    key = name.strip().lower()
    if key not in _SPLIT_ALIASES:
        raise ValueError(
            f"Unknown split {name!r}. Expected one of train/val/validation/test."
        )
    return _SPLIT_ALIASES[key]


def load_raw_split(
    dataset: str,
    split: str,
    *,
    cache_dir: Optional[str] = None,
    token: Optional[str] = None,
):
    """Load a raw HF split into a ``datasets.Dataset``.

    Parameters
    ----------
    dataset : {"cmv", "opinionqa", "prism"}
    split   : {"train", "val"|"validation", "test"}
    """
    from datasets import load_dataset

    return load_dataset(
        HF_DATASET_REPO,
        name=_resolve_subset(dataset),
        split=_resolve_split(split),
        cache_dir=cache_dir,
        token=token,
    )
