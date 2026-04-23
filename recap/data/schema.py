"""Schema adapters that normalize raw HF rows into the shape the rest of the
codebase consumes.

The public HF release (``holi-lab/ReCAP_datatset``) ships three subsets with
two different row shapes:

    CMV / PRISM  (binary pairwise preference)
        post_id, user_id, post,
        user_history           : list[{body, created_utc, type}]   (CMV)
        user_history           : list[{...}]                        (PRISM; inner
                                                                     shape varies,
                                                                     we fall back
                                                                     to text)
        preferred_responses    : list[str]
        dispreferred_responses : list[str]

    OpinionQA  (multiple-choice survey prediction)
        sample_id, user_id,
        target       : {qid, wave, key, question, options, answer}
        user_history : list[{wave, key, question, answer}]

These helpers produce a uniform internal view. The *task type* (binary vs. mcq)
is detected automatically from the row shape via :func:`detect_task_type`; all
downstream code (pipeline, scripts, training) branches on that signal.
"""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Tuple

TaskType = Literal["binary", "mcq"]


# ───────────────────────── core identifiers ─────────────────────────


def extract_post_id(row: Dict[str, Any]) -> str:
    return str(row.get("post_id") or row.get("sample_id") or row.get("OP") or "")


def extract_user_id(row: Dict[str, Any]) -> str:
    return str(row.get("user_id") or row.get("OP") or "")


def detect_task_type(row: Dict[str, Any]) -> TaskType:
    """Detect whether ``row`` belongs to an MCQ (OpinionQA) or binary (CMV /
    PRISM) task. Falls back to ``binary`` for already-flattened internal
    JSONL rows where the raw HF columns have been rewritten."""
    target = row.get("target")
    if isinstance(target, dict) and target.get("options"):
        return "mcq"
    return "binary"


# ───────────────────────── OpinionQA helpers ─────────────────────────


def _clean(value: Any) -> str:
    text = str(value or "")
    return " ".join(text.strip().split())


def _render_mcq_post(target: Dict[str, Any]) -> str:
    """Render an OpinionQA ``target`` dict as the predictor-facing post string.

    Mirrors ``origin/mcq_pokpo:bootstrapping/prepare_opinionqa_for_profiler.py``
    so the downstream predictor prompt sees the same ``{post}`` and
    ``{options_block}`` content the paper's evaluation used.
    """
    question = _clean(target.get("question"))
    if not question:
        return ""
    options = target.get("options") or []
    option_lines = [
        f"{i}. {_clean(opt)}"
        for i, opt in enumerate(options, start=1)
        if _clean(opt)
    ]
    header_parts = []
    wave = _clean(target.get("wave"))
    key = _clean(target.get("key"))
    if wave:
        header_parts.append(f"wave={wave}")
    if key:
        header_parts.append(f"key={key}")
    blocks: List[str] = []
    if header_parts:
        blocks.append(f"[{', '.join(header_parts)}]")
    blocks.append("Survey Question:")
    blocks.append(question)
    if option_lines:
        blocks.append("")
        blocks.append("Answer Options:")
        blocks.extend(option_lines)
    return "\n".join(blocks).strip()


def _render_options_block(options: List[str]) -> str:
    """Render ``options`` as the ``{options_block}`` slot in the MCQ predictor
    prompt (one option per line, 1-indexed)."""
    return "\n".join(
        f"{i}. {_clean(opt)}" for i, opt in enumerate(options, start=1) if _clean(opt)
    )


def _render_mcq_history_item(record: Dict[str, Any]) -> Optional[str]:
    question = _clean(record.get("question"))
    answer = _clean(record.get("answer"))
    if not question or not answer:
        return None
    header_parts = []
    wave = _clean(record.get("wave"))
    key = _clean(record.get("key"))
    if wave:
        header_parts.append(f"wave={wave}")
    if key:
        header_parts.append(f"key={key}")
    lines: List[str] = []
    if header_parts:
        lines.append(f"[{', '.join(header_parts)}]")
    lines.append(f"Question: {question}")
    lines.append(f"Answer: {answer}")
    return "\n".join(lines)


def extract_mcq_options(row: Dict[str, Any]) -> List[str]:
    """Return the ordered list of MCQ answer options (OpinionQA).

    Empty list for non-MCQ rows, so callers can check truthiness.
    """
    target = row.get("target") or {}
    options = target.get("options") or []
    return [_clean(opt) for opt in options if _clean(opt)]


def extract_mcq_gold_index(row: Dict[str, Any]) -> Optional[int]:
    """Return the 1-indexed position of the correct answer within
    ``extract_mcq_options(row)``. Returns ``None`` if the row is not MCQ or if
    the answer cannot be matched to an option."""
    target = row.get("target") or {}
    answer = _clean(target.get("answer"))
    if not answer:
        return None
    options = extract_mcq_options(row)
    answer_norm = answer.lower()
    for i, opt in enumerate(options, start=1):
        if opt.lower() == answer_norm:
            return i
    return None


def extract_mcq_options_block(row: Dict[str, Any]) -> str:
    return _render_options_block(extract_mcq_options(row))


# ──────────────────── post / passages / comments ─────────────────────


def extract_post(row: Dict[str, Any]) -> str:
    """Return the predictor-facing post/query string.

    - CMV / PRISM: the ``post`` field.
    - OpinionQA:   question + options rendered to match the paper's MCQ prompt.
    """
    post = row.get("post")
    if post:
        return str(post)
    target = row.get("target")
    if isinstance(target, dict):
        return _render_mcq_post(target)
    return ""


def _user_history_entries(row: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Canonicalize history entries to a list of ``{"body": str, ...}`` dicts.

    For OpinionQA, each history item is a ``{wave, key, question, answer}``
    record; we render it into the same "Question: X\\nAnswer: Y" body shape
    the paper's rebuttal scripts used so the profiler sees meaningful context.
    For CMV / PRISM the entries carry a ``body`` field directly.
    Legacy bootstrapped JSONL with a ``passages`` column is also supported.
    """
    raw = row.get("user_history") or row.get("passages") or []
    mcq_row = detect_task_type(row) == "mcq"
    out: List[Dict[str, Any]] = []
    for i, entry in enumerate(raw):
        if isinstance(entry, str):
            entry = {"body": entry}
        elif not isinstance(entry, dict):
            continue
        if mcq_row and (entry.get("question") or entry.get("answer")):
            body = _render_mcq_history_item(entry) or ""
        else:
            body = entry.get("body") or entry.get("passage") or entry.get("answer") or ""
            if isinstance(body, list):
                body = " ".join(str(x) for x in body)
            body = str(body).strip()
        if not body:
            continue
        try:
            idx = int(entry.get("passage_idx", i))
        except (TypeError, ValueError):
            idx = i
        new_entry = dict(entry)
        new_entry["body"] = body
        new_entry["passage_idx"] = idx
        out.append(new_entry)
    return out


def extract_passages(row: Dict[str, Any]) -> List[str]:
    """Return the list of user-history passage texts in their original order."""
    return [e["body"] for e in _user_history_entries(row)]


def extract_passage_entries(row: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Return canonicalized history dicts with synthesized ``passage_idx``."""
    return _user_history_entries(row)


def extract_comments(row: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Return candidate responses as ``[{"text": ..., "label": 0|1}]``.

    - CMV / PRISM: preferred (label 1) + dispreferred (label 0) responses.
    - OpinionQA:   empty list (MCQ tasks are handled through
      :func:`extract_mcq_options` + :func:`extract_mcq_gold_index` instead).

    Accepts legacy CMV column names (``delta_*_unique``) as a fallback.
    """
    preferred = (
        row.get("preferred_responses")
        or row.get("delta_1_unique")
        or row.get("delta_comments")
        or []
    )
    dispreferred = (
        row.get("dispreferred_responses")
        or row.get("delta_0_unique")
        or row.get("non_delta_comments")
        or []
    )
    comments: List[Dict[str, Any]] = []
    for t in preferred:
        text = (t or "").strip() if isinstance(t, str) else str(t).strip()
        if text:
            comments.append({"text": text, "label": 1})
    for t in dispreferred:
        text = (t or "").strip() if isinstance(t, str) else str(t).strip()
        if text:
            comments.append({"text": text, "label": 0})
    return comments


def extract_passages_and_scores(
    row: Dict[str, Any],
    *,
    score_field: str = "passage_f1_scores",
) -> Tuple[List[str], List[float]]:
    """For utility-scored rows: return ``(passage_texts, relevance_scores)``
    aligned by position. Missing scores default to ``0.0``."""
    entries = _user_history_entries(row)
    f1_map = row.get(score_field) or {}
    passages: List[str] = []
    scores: List[float] = []
    for entry in entries:
        passages.append(entry["body"])
        try:
            scores.append(float(f1_map.get(str(entry["passage_idx"]), 0.0)))
        except (TypeError, ValueError):
            scores.append(0.0)
    return passages, scores


def passages_column(row: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Return a legacy-style ``passages`` list (``[{"passage_idx", "body"}]``)
    so downstream writers that pass through the raw column keep working."""
    return [
        {"passage_idx": e["passage_idx"], "body": e["body"]}
        for e in _user_history_entries(row)
    ]


__all__ = [
    "TaskType",
    "detect_task_type",
    "extract_post_id",
    "extract_user_id",
    "extract_post",
    "extract_passages",
    "extract_passage_entries",
    "extract_comments",
    "extract_passages_and_scores",
    "extract_mcq_options",
    "extract_mcq_gold_index",
    "extract_mcq_options_block",
    "passages_column",
]
