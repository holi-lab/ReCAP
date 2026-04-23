"""Shared helpers for loading and rendering system/user prompts.

All prompts in this repo are YAML with two fields: ``system_prompt`` and
``user_prompt``. The user prompt is a Python ``.format()`` template whose
required placeholders depend on the call site (e.g. ``{post}``, ``{passages}``,
``{user_profile}``, ``{comment}``).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence, Union

from recap.utils.io import load_yaml

PathLike = Union[str, Path]


@dataclass(frozen=True)
class PromptTemplate:
    system: str
    user_template: str

    def render_user(self, **kwargs: Any) -> str:
        return self.user_template.format(**kwargs)

    def as_chat(self, **kwargs: Any) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": self.system},
            {"role": "user", "content": self.render_user(**kwargs)},
        ]


def load_prompt(path: PathLike) -> PromptTemplate:
    data = load_yaml(path)
    system = str(data.get("system_prompt", "")).strip()
    user = str(data.get("user_prompt", "")).strip()
    if not user:
        raise ValueError(f"Prompt file {path} is missing `user_prompt`.")
    return PromptTemplate(system=system, user_template=user)


def format_passages(passages: Sequence[str]) -> str:
    """Format a list of user-record passages for inclusion in a prompt.

    Empty/whitespace-only entries are dropped; remaining passages are
    renumbered sequentially starting at 1 so the prompt never contains gaps
    like ``[Passage 1] ... [Passage 3]``.
    """
    parts = []
    counter = 1
    for p in passages:
        text = (p or "").strip()
        if text:
            parts.append(f"[Passage {counter}]\n{text}")
            counter += 1
    return "\n\n".join(parts)
