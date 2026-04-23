"""Two-stage Query Generator (§3.3.3, Appendix D.1, D.6).

Stage 1: given the post, produce a single user-focused question about information
         not explicitly stated in the post (``user_focused_question.yaml``).
Stage 2: conditioned on (post, stage-1 question), produce a single retrieval
         query that grounds the user attribute in salient post cues
         (``post_contextualized_query.yaml``).

The ``QueryGenerator`` abstract base exposes three public methods:

    stage1(post, temperature)                  → stage-1 question
    stage2(post, question, temperature)        → stage-2 retrieval query
    generate(post, stage1_temperature=0,
             stage2_temperature=0)             → both chained (inference default T=0)

Subclasses implement ``chat(system, user, temperature, max_tokens)`` once —
everything above is provided by the base class.
"""
from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import aiohttp

from recap.utils.prompts import PathLike, load_prompt

_PROMPTS_DIR = Path(__file__).parent / "prompts"

# Default CMV prompts (paper §3.3.3, Appendix D.6).
STAGE1_PATH = _PROMPTS_DIR / "user_focused_question.yaml"
STAGE2_PATH = _PROMPTS_DIR / "post_contextualized_query.yaml"

# OpinionQA and PRISM use dataset-specific QG prompts (§4.3 Generalization).
STAGE1_PATH_OPINIONQA = _PROMPTS_DIR / "user_focused_question_opinionqa.yaml"
STAGE2_PATH_OPINIONQA = _PROMPTS_DIR / "post_contextualized_query_opinionqa.yaml"
STAGE1_PATH_PRISM = _PROMPTS_DIR / "user_focused_question_prism.yaml"
STAGE2_PATH_PRISM = _PROMPTS_DIR / "post_contextualized_query_prism.yaml"


def prompt_paths_for(dataset: str) -> tuple:
    """Return ``(stage1_path, stage2_path)`` for the given dataset name."""
    key = dataset.strip().lower()
    if key == "cmv":
        return STAGE1_PATH, STAGE2_PATH
    if key == "opinionqa":
        return STAGE1_PATH_OPINIONQA, STAGE2_PATH_OPINIONQA
    if key == "prism":
        return STAGE1_PATH_PRISM, STAGE2_PATH_PRISM
    raise ValueError(
        f"Unknown dataset {dataset!r}. Expected one of cmv / opinionqa / prism."
    )


@dataclass
class QueryGeneratorOutput:
    user_focused_question: str
    retrieval_query: str


class QueryGenerator:
    """Abstract base. Subclasses implement ``chat()``."""

    # ── Stage-level primitives ────────────────────────────────────────────
    async def stage1(
        self,
        post: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 256,
        prompt_path: PathLike = STAGE1_PATH,
    ) -> str:
        prompt = load_prompt(prompt_path)
        question = await self.chat(
            system=prompt.system,
            user=prompt.render_user(post=post),
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return question.strip()

    async def stage2(
        self,
        post: str,
        user_focused_question: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 256,
        prompt_path: PathLike = STAGE2_PATH,
    ) -> str:
        prompt = load_prompt(prompt_path)
        query = await self.chat(
            system=prompt.system,
            user=prompt.render_user(
                post=post, user_focused_question=user_focused_question
            ),
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return query.strip()

    # ── Chained inference (Appendix D.1) ──────────────────────────────────
    async def generate(
        self,
        post: str,
        *,
        stage1_temperature: float = 0.0,
        stage2_temperature: float = 0.0,
        max_tokens: int = 256,
        stage1_prompt: PathLike = STAGE1_PATH,
        stage2_prompt: PathLike = STAGE2_PATH,
    ) -> QueryGeneratorOutput:
        question = await self.stage1(
            post,
            temperature=stage1_temperature,
            max_tokens=max_tokens,
            prompt_path=stage1_prompt,
        )
        query = await self.stage2(
            post,
            question,
            temperature=stage2_temperature,
            max_tokens=max_tokens,
            prompt_path=stage2_prompt,
        )
        return QueryGeneratorOutput(
            user_focused_question=question, retrieval_query=query
        )

    # ── Backend hook ──────────────────────────────────────────────────────
    async def chat(
        self, *, system: str, user: str, temperature: float, max_tokens: int
    ) -> str:
        """Subclasses override — single LLM chat call returning raw text."""
        raise NotImplementedError


class LocalQueryGenerator(QueryGenerator):
    def __init__(
        self,
        model_name: str,
        tensor_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.9,
        max_model_len: int = 8192,
        **kwargs: Any,
    ):
        try:
            from vllm import LLM, SamplingParams
        except ImportError as exc:
            raise ImportError(
                "vLLM is required for the 'local' query generator backend."
            ) from exc
        self._SamplingParams = SamplingParams
        self.llm = LLM(
            model=model_name,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            **kwargs,
        )
        self.tokenizer = self.llm.get_tokenizer()

    async def chat(
        self, *, system: str, user: str, temperature: float, max_tokens: int
    ) -> str:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        rendered = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        sampling = self._SamplingParams(temperature=temperature, max_tokens=max_tokens)
        # vLLM is sync; run in a thread so the API stays async.
        outputs = await asyncio.to_thread(
            self.llm.generate, [rendered], sampling, use_tqdm=False
        )
        return outputs[0].outputs[0].text.strip()


class OpenRouterQueryGenerator(QueryGenerator):
    def __init__(
        self,
        model_name: str,
        api_key: Optional[str] = None,
        base_url: str = "https://openrouter.ai/api/v1",
        max_concurrency: int = 15,
        timeout: float = 120.0,
        max_retries: int = 3,
        retry_base_delay: float = 2.0,
    ):
        self.model_name = model_name
        self.api_key = api_key or os.environ.get("OPENROUTER_API_KEY")
        if not self.api_key:
            raise RuntimeError("OPENROUTER_API_KEY is not set.")
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_base_delay = retry_base_delay
        self.semaphore = asyncio.Semaphore(max_concurrency)
        self.api_url = base_url.rstrip("/") + "/chat/completions"
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        referer = os.environ.get("OPENROUTER_SITE_URL")
        title = os.environ.get("OPENROUTER_APP_NAME")
        if referer:
            self.headers["HTTP-Referer"] = referer
        if title:
            self.headers["X-Title"] = title

    async def chat(
        self, *, system: str, user: str, temperature: float, max_tokens: int
    ) -> str:
        payload: Dict[str, Any] = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        client_timeout = aiohttp.ClientTimeout(total=self.timeout)
        attempt = 0
        while True:
            try:
                async with self.semaphore:
                    async with aiohttp.ClientSession(
                        timeout=client_timeout, headers=self.headers
                    ) as session:
                        async with session.post(self.api_url, json=payload) as resp:
                            if resp.status == 200:
                                data = await resp.json()
                                choice = (data.get("choices") or [{}])[0]
                                content = (choice.get("message") or {}).get("content") or ""
                                return content.strip()
                            body = await resp.text()
                            if resp.status == 429 or resp.status >= 500:
                                if attempt >= self.max_retries:
                                    raise RuntimeError(
                                        f"OpenRouter API error {resp.status}: {body}"
                                    )
                                await asyncio.sleep(
                                    min(self.retry_base_delay * (2 ** attempt), 60)
                                )
                                attempt += 1
                                continue
                            raise RuntimeError(
                                f"OpenRouter API error {resp.status}: {body}"
                            )
            except (aiohttp.ClientError, asyncio.TimeoutError):
                if attempt >= self.max_retries:
                    raise
                await asyncio.sleep(min(self.retry_base_delay * (2 ** attempt), 60))
                attempt += 1


def create_query_generator(
    backend: str,
    model_name: Optional[str] = None,
    *,
    model: Optional[str] = None,
    **kwargs: Any,
) -> QueryGenerator:
    """``model_name`` and ``model`` are accepted as aliases so YAML configs can
    use the shorter ``model:`` key consistently across train / inference files."""
    if model_name and model and model_name != model:
        raise ValueError(
            f"create_query_generator got conflicting `model_name={model_name!r}` "
            f"and `model={model!r}`; specify only one."
        )
    resolved = model_name or model
    if not resolved:
        raise ValueError("create_query_generator requires `model_name` (or `model`).")
    if backend == "local":
        return LocalQueryGenerator(model_name=resolved, **kwargs)
    if backend == "openrouter":
        return OpenRouterQueryGenerator(model_name=resolved, **kwargs)
    raise ValueError(f"Unknown query generator backend: {backend!r}")
