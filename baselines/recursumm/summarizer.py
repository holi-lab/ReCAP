from typing import List, Sequence

import yaml


def _format_passages(passages: Sequence[str]) -> str:
    return "\n\n".join([f"[Passage {i + 1}]\n{p}" for i, p in enumerate(passages)])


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
        summary: str,
        passages: List[str],
        post: str = "",
        **sampling_kwargs,
    ):
        sampling_params = self._SamplingParams(
            temperature=temperature,
            max_tokens=max_tokens,
            **sampling_kwargs,
        )

        with open(prompt_name, "r") as prompt_file:
            prompt = yaml.safe_load(prompt_file)
        passages_text = _format_passages(passages)
        user_messages = prompt["user_prompt"].format(
            summary=summary,
            passages=passages_text,
        )
        system_messages = prompt["system_prompt"]

        chat_template = [
            {"role": "system", "content": system_messages},
            {"role": "user", "content": user_messages},
        ]

        vllm_prompt = self.tokenizer.apply_chat_template(
            chat_template,
            tokenize=False,
            add_generation_prompt=True,
        )
        llm_response = self.llm.generate(
            vllm_prompt,
            sampling_params=sampling_params,
            use_tqdm=False,
        )
        return llm_response[0].outputs[0].text.strip()
