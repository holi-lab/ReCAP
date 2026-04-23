"""Thin vLLM wrapper used by the HSUMM hierarchical summarizer.

The HSUMM prompts take a ``{passages}`` placeholder only (no post conditioning).
"""
from __future__ import annotations

from typing import List, Sequence

import yaml


def _format_passages(passages: Sequence[str]) -> str:
    return "\n\n".join(f"[Passage {i + 1}]\n{p}" for i, p in enumerate(passages))


class LlamaProfiler:
    def __init__(
        self,
        model_name: str,
        tensor_parallel_size: int,
        gpu_memory_utilization: float,
        max_model_len: int,
        **kwargs,
    ):
        from vllm import LLM, SamplingParams
        self._SamplingParams = SamplingParams
        self.llm = LLM(
            model=model_name,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            **kwargs,
        )
        self.tokenizer = self.llm.get_tokenizer()

    def generate(
        self,
        prompt_name: str,
        temperature: float,
        max_tokens: int,
        passages: List[str],
        post: str = "",
        **sampling_kwargs,
    ) -> str:
        sampling_params = self._SamplingParams(
            temperature=temperature, max_tokens=max_tokens, **sampling_kwargs,
        )
        with open(prompt_name, "r", encoding="utf-8") as f:
            prompt = yaml.safe_load(f)
        user_messages = prompt["user_prompt"].format(
            passages=_format_passages(passages), post=post,
        )
        chat = [
            {"role": "system", "content": prompt["system_prompt"]},
            {"role": "user", "content": user_messages},
        ]
        rendered = self.tokenizer.apply_chat_template(
            chat, tokenize=False, add_generation_prompt=True,
        )
        outputs = self.llm.generate(rendered, sampling_params=sampling_params, use_tqdm=False)
        return outputs[0].outputs[0].text.strip()
