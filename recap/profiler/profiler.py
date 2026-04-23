"""User profile generation (§3.2, Appendix C.3).

Two backends:
  - ``LocalProfiler``: synchronous vLLM (requires ``pip install -e ".[vllm]"``).
  - ``OpenRouterProfiler``: async HTTP via OpenRouter.
"""
from __future__ import annotations

import asyncio
import os
from typing import Any, Dict, List, Optional, Sequence, Union

import aiohttp

from recap.utils.prompts import PathLike, format_passages, load_prompt


def _load_vllm():
    try:
        from vllm import LLM, SamplingParams
    except ImportError as exc:
        raise ImportError(
            "vLLM is required for the 'local' profiler backend. "
            'Install with `pip install -e ".[vllm]"` or use the openrouter backend.'
        ) from exc
    return LLM, SamplingParams


class LocalProfiler:
    def __init__(
        self,
        model_name: str,
        tensor_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.9,
        max_model_len: int = 16384,
        **kwargs: Any,
    ):
        LLM, SamplingParams = _load_vllm()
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
        prompt_path: PathLike,
        passages: Sequence[str],
        post: str = "",
        *,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        passages_text: Optional[str] = None,
        **sampling_kwargs: Any,
    ) -> str:
        prompt = load_prompt(prompt_path)
        rendered_passages = (
            passages_text if passages_text is not None else format_passages(passages)
        )
        messages = prompt.as_chat(passages=rendered_passages, post=post)
        vllm_prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        sampling_params = self._SamplingParams(
            temperature=temperature, max_tokens=max_tokens, **sampling_kwargs
        )
        outputs = self.llm.generate(vllm_prompt, sampling_params=sampling_params, use_tqdm=False)
        return outputs[0].outputs[0].text.strip()


class OpenRouterProfiler:
    def __init__(
        self,
        model_name: str,
        api_key: Optional[str] = None,
        base_url: str = "https://openrouter.ai/api/v1",
        max_concurrency: int = 15,
        site_url: Optional[str] = None,
        app_name: Optional[str] = None,
        max_retries: int = 3,
        retry_base_delay: float = 2.0,
        providers: Optional[List[str]] = None,
        allow_fallbacks: bool = False,
        timeout: float = 120.0,
        **kwargs: Any,
    ):
        self.model_name = model_name
        self.api_key = api_key or os.environ.get("OPENROUTER_API_KEY")
        if not self.api_key:
            raise RuntimeError("OPENROUTER_API_KEY is not set.")
        self.max_retries = max_retries
        self.retry_base_delay = retry_base_delay
        self.timeout = timeout

        headers: Dict[str, str] = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        referer = site_url or os.environ.get("OPENROUTER_SITE_URL")
        title = app_name or os.environ.get("OPENROUTER_APP_NAME")
        if referer:
            headers["HTTP-Referer"] = referer
        if title:
            headers["X-Title"] = title
        self.headers = headers

        base = base_url.rstrip("/")
        self.api_url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"

        self.provider_routing: Optional[Dict[str, Any]] = None
        if providers:
            self.provider_routing = {"order": providers, "allow_fallbacks": allow_fallbacks}

        self.semaphore = asyncio.Semaphore(max_concurrency)
        self.extra_payload = kwargs

    async def generate(
        self,
        prompt_path: PathLike,
        passages: Sequence[str],
        post: str = "",
        *,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        passages_text: Optional[str] = None,
        **sampling_kwargs: Any,
    ) -> str:
        prompt = load_prompt(prompt_path)
        rendered_passages = (
            passages_text if passages_text is not None else format_passages(passages)
        )
        messages = prompt.as_chat(passages=rendered_passages, post=post)
        payload: Dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            **self.extra_payload,
            **sampling_kwargs,
        }
        if self.provider_routing:
            payload["provider"] = self.provider_routing
        response = await self._request(payload)
        choice = (response.get("choices") or [{}])[0]
        content = (choice.get("message") or {}).get("content") or choice.get("text") or ""
        return content.strip()

    async def _request(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        attempt = 0
        client_timeout = aiohttp.ClientTimeout(total=self.timeout)
        while True:
            try:
                async with self.semaphore:
                    async with aiohttp.ClientSession(
                        timeout=client_timeout, headers=self.headers
                    ) as session:
                        async with session.post(self.api_url, json=payload) as response:
                            if response.status == 200:
                                return await response.json()
                            body = await response.text()
                            if response.status == 429 or response.status >= 500:
                                if self.max_retries is not None and attempt >= self.max_retries:
                                    raise RuntimeError(
                                        f"OpenRouter API error {response.status}: {body}"
                                    )
                                wait = min(self.retry_base_delay * (2**attempt), 60)
                                await asyncio.sleep(wait)
                                attempt += 1
                                continue
                            raise RuntimeError(
                                f"OpenRouter API error {response.status}: {body}"
                            )
            except (aiohttp.ClientError, asyncio.TimeoutError):
                if self.max_retries is not None and attempt >= self.max_retries:
                    raise
                wait = min(self.retry_base_delay * (2**attempt), 60)
                await asyncio.sleep(wait)
                attempt += 1


def create_profiler(
    backend: str,
    model_name: Optional[str] = None,
    *,
    model: Optional[str] = None,
    **kwargs: Any,
) -> Union[LocalProfiler, OpenRouterProfiler]:
    """``model_name`` and ``model`` are accepted as aliases so YAML configs can
    use the shorter ``model:`` key consistently across train / inference files."""
    if model_name and model and model_name != model:
        raise ValueError(
            f"create_profiler got conflicting `model_name={model_name!r}` and "
            f"`model={model!r}`; specify only one."
        )
    resolved = model_name or model
    if not resolved:
        raise ValueError("create_profiler requires `model_name` (or `model`).")
    if backend == "local":
        return LocalProfiler(model_name=resolved, **kwargs)
    if backend == "openrouter":
        max_concurrency = kwargs.pop("max_concurrency", 15)
        return OpenRouterProfiler(model_name=resolved, max_concurrency=max_concurrency, **kwargs)
    raise ValueError(f"Unknown profiler backend: {backend!r}")
