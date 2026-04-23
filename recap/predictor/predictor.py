"""View-change predictor (§3.2). Returns yes/no logprobs.

Three prompts are shipped under ``recap/predictor/prompts/`` covering the paper's
three conditioning settings:

  - ``with_profile.yaml``       Appendix B.1 (user profile)
  - ``retrieval_only.yaml``     Appendix B.2 (raw user history)
  - ``no_personalization.yaml`` Appendix B.3 (post + comment only)

Both LocalPredictor (vLLM) and OpenRouterPredictor (HTTP) expose the same API:

  >>> await predictor.get_probs(prompt_path, temperature=0.0, max_tokens=1,
  ...                           user_profile=p, post=x, comment=c)
  # → np.ndarray([P(no), P(yes)])
"""
from __future__ import annotations

import asyncio
import os
import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import aiohttp
import numpy as np

from recap.utils.prompts import PathLike, load_prompt

LOG = logging.getLogger(__name__)


def _extract_probs_from_top_logprobs(top_logprobs: Optional[List[Any]]) -> np.ndarray:
    """Normalize yes/no probabilities from a list of top_logprobs entries.

    Returns the uninformative prior ``[0.5, 0.5]`` when neither "yes" nor "no"
    appears in the top-k logprobs; callers should treat that as a fallback
    rather than an actual uncertainty estimate.
    """
    if not top_logprobs:
        LOG.warning("predictor returned empty top_logprobs; falling back to [0.5, 0.5].")
        return np.array([0.5, 0.5])

    best_yes: Optional[float] = None
    best_no: Optional[float] = None
    for item in top_logprobs:
        if isinstance(item, dict):
            token_val = item.get("decoded_token") or item.get("token", "")
            logprob = item.get("logprob")
        else:
            token_val = getattr(item, "decoded_token", None) or getattr(item, "token", "")
            logprob = getattr(item, "logprob", None)
        token = (token_val or "").strip().lower()
        if logprob is None:
            continue
        if token == "yes" and (best_yes is None or logprob > best_yes):
            best_yes = float(logprob)
        elif token == "no" and (best_no is None or logprob > best_no):
            best_no = float(logprob)

    if best_yes is None and best_no is None:
        LOG.warning(
            "predictor top_logprobs did not contain yes/no tokens; "
            "falling back to [0.5, 0.5]."
        )
        return np.array([0.5, 0.5])

    p_yes = float(np.exp(best_yes)) if best_yes is not None else 0.0
    p_no = float(np.exp(best_no)) if best_no is not None else 0.0
    total = p_yes + p_no
    if total <= 0:
        LOG.warning("predictor yes/no probabilities summed to zero; falling back.")
        return np.array([0.5, 0.5])
    return np.array([p_no / total, p_yes / total])


def _extract_probs_from_option_logprobs(
    top_logprobs: Optional[List[Any]], num_options: int,
) -> np.ndarray:
    """Normalize probabilities over ``num_options`` option-index tokens.

    Used by the OpinionQA MCQ predictor (§4.3): the model is asked to emit a
    single digit ``1``, ``2``, ..., ``num_options``; we collect the logprob of
    each digit token from the top-k logprobs and normalize. If the option count
    exceeds the number of single-digit tokens (>9), we fall back to matching the
    leading digit of multi-char tokens — sufficient in practice because all
    OpinionQA options in the paper have ≤ 9 choices.
    """
    uniform = np.full(num_options, 1.0 / max(num_options, 1))
    if not top_logprobs or num_options <= 0:
        LOG.warning("MCQ predictor returned empty top_logprobs; falling back to uniform.")
        return uniform

    best: Dict[int, float] = {}
    for item in top_logprobs:
        if isinstance(item, dict):
            token_val = item.get("decoded_token") or item.get("token", "")
            logprob = item.get("logprob")
        else:
            token_val = getattr(item, "decoded_token", None) or getattr(item, "token", "")
            logprob = getattr(item, "logprob", None)
        if logprob is None:
            continue
        token = (token_val or "").strip()
        if not token:
            continue
        # Accept a plain digit, optionally prefixed by "." / ")" etc.
        head = token[0]
        if not head.isdigit():
            continue
        try:
            idx = int(head)
        except ValueError:
            continue
        if 1 <= idx <= num_options:
            if idx not in best or logprob > best[idx]:
                best[idx] = float(logprob)

    if not best:
        LOG.warning(
            "MCQ predictor top_logprobs did not contain option-index tokens 1..%d; "
            "falling back to uniform.", num_options,
        )
        return uniform

    probs = np.zeros(num_options, dtype=np.float64)
    for idx, lp in best.items():
        probs[idx - 1] = float(np.exp(lp))
    total = probs.sum()
    if total <= 0:
        LOG.warning("MCQ predictor option probabilities summed to zero; falling back.")
        return uniform
    return probs / total


def _load_vllm():
    try:
        from vllm import LLM, SamplingParams
    except ImportError as exc:
        raise ImportError(
            "vLLM is required for the 'local' predictor backend. "
            'Install with `pip install -e ".[vllm]"` or use the openrouter backend.'
        ) from exc
    return LLM, SamplingParams


_TOKENIZER_CACHE: Dict[str, Any] = {}


def _render_chat_template(model_name: str, system: str, user: str) -> Optional[str]:
    """Render messages using the target model's tokenizer chat template, if available."""
    try:
        from transformers import AutoTokenizer
    except ImportError:
        return None
    try:
        tokenizer = _TOKENIZER_CACHE.get(model_name)
        if tokenizer is None:
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            _TOKENIZER_CACHE[model_name] = tokenizer
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        return None


class LocalPredictor:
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

    def _render(self, prompt_path: PathLike, **fields: Any) -> str:
        prompt = load_prompt(prompt_path)
        messages = prompt.as_chat(**fields)
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    def evaluate(
        self,
        prompt_path: PathLike,
        *,
        temperature: float = 0.0,
        max_tokens: int = 1,
        user_profile: str = "",
        post: str = "",
        comment: str = "",
        **kwargs: Any,
    ) -> str:
        sampling = self._SamplingParams(temperature=temperature, max_tokens=max_tokens, **kwargs)
        rendered = self._render(
            prompt_path, user_profile=user_profile, post=post, comment=comment
        )
        outputs = self.llm.generate([rendered], sampling_params=sampling, use_tqdm=False)
        return outputs[0].outputs[0].text.strip()

    def get_probs(
        self,
        prompt_path: PathLike,
        *,
        temperature: float = 0.0,
        user_profile: str = "",
        post: str = "",
        comment: str = "",
        top_logprobs: int = 20,
        **kwargs: Any,
    ) -> np.ndarray:
        sampling = self._SamplingParams(
            temperature=temperature, max_tokens=1, logprobs=top_logprobs, **kwargs
        )
        rendered = self._render(
            prompt_path, user_profile=user_profile, post=post, comment=comment
        )
        outputs = self.llm.generate([rendered], sampling_params=sampling, use_tqdm=False)
        out = outputs[0].outputs[0]
        logprobs = getattr(out, "logprobs", None)
        if not logprobs:
            LOG.warning("vLLM predictor returned no logprobs; falling back to [0.5, 0.5].")
            return np.array([0.5, 0.5])
        first = logprobs[0]
        if isinstance(first, dict):
            top = list(first.values())
        elif isinstance(first, list):
            top = first
        else:
            top = None
        return _extract_probs_from_top_logprobs(top)

    def get_mcq_probs(
        self,
        prompt_path: PathLike,
        *,
        num_options: int,
        temperature: float = 0.0,
        user_profile: str = "",
        post: str = "",
        options_block: str = "",
        top_logprobs: int = 20,
        **kwargs: Any,
    ) -> np.ndarray:
        """MCQ predictor head (§4.3, OpinionQA).

        Renders a prompt with ``{user_profile}``, ``{post}``, ``{options_block}``
        slots (see ``recap/predictor/prompts/mcq_with_profile.yaml``) and
        extracts logprobs for digit tokens ``1..num_options``.
        """
        sampling = self._SamplingParams(
            temperature=temperature, max_tokens=1, logprobs=top_logprobs, **kwargs
        )
        rendered = self._render(
            prompt_path,
            user_profile=user_profile,
            post=post,
            options_block=options_block,
        )
        outputs = self.llm.generate([rendered], sampling_params=sampling, use_tqdm=False)
        out = outputs[0].outputs[0]
        logprobs = getattr(out, "logprobs", None)
        if not logprobs:
            LOG.warning("vLLM MCQ predictor returned no logprobs; falling back to uniform.")
            return np.full(num_options, 1.0 / max(num_options, 1))
        first = logprobs[0]
        if isinstance(first, dict):
            top = list(first.values())
        elif isinstance(first, list):
            top = first
        else:
            top = None
        return _extract_probs_from_option_logprobs(top, num_options)


class OpenRouterPredictor:
    def __init__(
        self,
        model_name: str,
        *,
        prompt_model_name: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: str = "https://openrouter.ai/api/v1",
        site_url: Optional[str] = None,
        app_name: Optional[str] = None,
        providers: Optional[List[str]] = None,
        allow_fallbacks: bool = False,
        max_retries: Optional[int] = 4,
        retry_backoff: float = 2.0,
        max_concurrent_requests: int = 20,
        timeout: float = 120.0,
    ):
        self.model_name = model_name
        self.prompt_model_name = prompt_model_name or model_name
        self.max_retries = max_retries
        self.retry_backoff = retry_backoff
        self.timeout = timeout
        self.semaphore = asyncio.Semaphore(max_concurrent_requests)

        self.api_key = api_key or os.environ.get("OPENROUTER_API_KEY")
        if not self.api_key:
            raise RuntimeError("OPENROUTER_API_KEY is not set.")

        self.headers: Dict[str, str] = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        referer = site_url or os.environ.get("OPENROUTER_SITE_URL")
        title = app_name or os.environ.get("OPENROUTER_APP_NAME")
        if referer:
            self.headers["HTTP-Referer"] = referer
        if title:
            self.headers["X-Title"] = title

        base = base_url.rstrip("/")
        self.api_url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"

        self.provider_routing: Optional[Dict[str, Any]] = None
        if providers:
            self.provider_routing = {"order": providers, "allow_fallbacks": allow_fallbacks}

    def _render(self, prompt_path: PathLike, **fields: Any) -> Tuple[str, str]:
        prompt = load_prompt(prompt_path)
        return prompt.system, prompt.render_user(**fields)

    def _build_payload(
        self,
        system: str,
        user: str,
        *,
        temperature: float,
        max_tokens: int,
        logprobs: bool,
        top_logprobs: int = 20,
    ) -> Dict[str, Any]:
        rendered = _render_chat_template(self.prompt_model_name, system, user)
        body: Dict[str, Any]
        if rendered:
            body = {"prompt": rendered}
        else:
            body = {
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ]
            }
        body["model"] = self.model_name
        body["temperature"] = temperature
        body["max_tokens"] = max_tokens
        if logprobs:
            body["logprobs"] = True
            body["top_logprobs"] = top_logprobs
        if self.provider_routing:
            body["provider"] = self.provider_routing
        return body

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
                                wait = min(self.retry_backoff ** attempt, 60)
                                await asyncio.sleep(wait)
                                attempt += 1
                                continue
                            raise RuntimeError(
                                f"OpenRouter API error {response.status}: {body}"
                            )
            except (aiohttp.ClientError, asyncio.TimeoutError):
                if self.max_retries is not None and attempt >= self.max_retries:
                    raise
                wait = min(self.retry_backoff ** attempt, 60)
                await asyncio.sleep(wait)
                attempt += 1

    async def evaluate(
        self,
        prompt_path: PathLike,
        *,
        temperature: float = 0.0,
        max_tokens: int = 1,
        user_profile: str = "",
        post: str = "",
        comment: str = "",
    ) -> str:
        system, user = self._render(
            prompt_path, user_profile=user_profile, post=post, comment=comment
        )
        payload = self._build_payload(
            system, user, temperature=temperature, max_tokens=max_tokens, logprobs=False
        )
        response = await self._request(payload)
        choice = (response.get("choices") or [{}])[0]
        content = (choice.get("message") or {}).get("content") or choice.get("text") or ""
        return content.strip()

    async def get_probs(
        self,
        prompt_path: PathLike,
        *,
        temperature: float = 0.0,
        user_profile: str = "",
        post: str = "",
        comment: str = "",
        top_logprobs: int = 20,
    ) -> np.ndarray:
        system, user = self._render(
            prompt_path, user_profile=user_profile, post=post, comment=comment
        )
        payload = self._build_payload(
            system, user, temperature=temperature, max_tokens=1, logprobs=True, top_logprobs=top_logprobs
        )
        response = await self._request(payload)
        choice = (response.get("choices") or [{}])[0]
        logprobs_field = choice.get("logprobs") or {}
        content = (logprobs_field.get("content") or [None])[0]
        top = content.get("top_logprobs") if isinstance(content, dict) else None
        return _extract_probs_from_top_logprobs(top)

    async def get_mcq_probs(
        self,
        prompt_path: PathLike,
        *,
        num_options: int,
        temperature: float = 0.0,
        user_profile: str = "",
        post: str = "",
        options_block: str = "",
        top_logprobs: int = 20,
    ) -> np.ndarray:
        """MCQ predictor head for OpenRouter (§4.3, OpinionQA). See
        :meth:`LocalPredictor.get_mcq_probs` for the logic."""
        system, user = self._render(
            prompt_path,
            user_profile=user_profile,
            post=post,
            options_block=options_block,
        )
        payload = self._build_payload(
            system, user, temperature=temperature, max_tokens=1,
            logprobs=True, top_logprobs=top_logprobs,
        )
        response = await self._request(payload)
        choice = (response.get("choices") or [{}])[0]
        logprobs_field = choice.get("logprobs") or {}
        content = (logprobs_field.get("content") or [None])[0]
        top = content.get("top_logprobs") if isinstance(content, dict) else None
        return _extract_probs_from_option_logprobs(top, num_options)


def create_predictor(
    backend: str,
    model_name: Optional[str] = None,
    *,
    model: Optional[str] = None,
    **kwargs: Any,
) -> Union[LocalPredictor, OpenRouterPredictor]:
    """``model_name`` and ``model`` are accepted as aliases so YAML configs can
    use the shorter ``model:`` key consistently across train / inference files."""
    if model_name and model and model_name != model:
        raise ValueError(
            f"create_predictor got conflicting `model_name={model_name!r}` and "
            f"`model={model!r}`; specify only one."
        )
    resolved = model_name or model
    if not resolved:
        raise ValueError("create_predictor requires `model_name` (or `model`).")
    if backend == "local":
        return LocalPredictor(model_name=resolved, **kwargs)
    if backend == "openrouter":
        return OpenRouterPredictor(model_name=resolved, **kwargs)
    raise ValueError(f"Unknown predictor backend: {backend!r}")
