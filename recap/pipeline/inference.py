"""End-to-end inference pipeline (Figure 2a-c).

  1. Query Generator     → retrieval query for the given post.
  2. Retriever (BGE-M3)  → top-k user records.
  3. Profiler            → compact textual user profile.
  4. Predictor           → candidate scoring per the task type:
                             - ``binary`` (CMV / PRISM): yes/no view-change or
                               preference prediction, one call per candidate
                               response, aggregated with F1 / AUC.
                             - ``mcq`` (OpinionQA, §4.3): one call per post
                               returning option probabilities, aggregated with
                               accuracy.

This module orchestrates the pieces; concrete model backends come from
``recap.query_generator``, ``recap.retrieval``, ``recap.profiler``,
``recap.predictor``.
"""
from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from recap.profiler import create_profiler
from recap.profiler.profiler import LocalProfiler, OpenRouterProfiler
from recap.query_generator import (
    STAGE1_PATH,
    STAGE2_PATH,
    QueryGenerator,
    create_query_generator,
    prompt_paths_for,
)
from recap.retrieval import BGERetriever


@dataclass
class CommentPrediction:
    comment: str
    label: int
    p_yes: float
    prediction: int


@dataclass
class MCQPrediction:
    options: List[str]
    gold_index: Optional[int]
    predicted_index: int
    option_probs: List[float]
    is_correct: Optional[bool]


@dataclass
class InstanceResult:
    post_id: str
    query: str
    user_focused_question: str
    retrieved_indices: List[int]
    profile: str
    task_type: str = "binary"
    comments: List[CommentPrediction] = field(default_factory=list)
    mcq: Optional[MCQPrediction] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class Pipeline:
    def __init__(
        self,
        query_generator: QueryGenerator,
        retriever: BGERetriever,
        profiler,
        predictor,
        *,
        profiler_prompt_path: str,
        predictor_prompt_path: str,
        stage1_prompt_path: str = str(STAGE1_PATH),
        stage2_prompt_path: str = str(STAGE2_PATH),
        task_type: str = "binary",
        top_k: int = 5,
        profile_temperature: float = 0.0,
        predict_temperature: float = 0.0,
        max_profile_tokens: int = 1024,
    ):
        if task_type not in {"binary", "mcq"}:
            raise ValueError(f"task_type must be 'binary' or 'mcq', got {task_type!r}.")
        self.query_generator = query_generator
        self.retriever = retriever
        self.profiler = profiler
        self.predictor = predictor
        self.profiler_prompt_path = profiler_prompt_path
        self.predictor_prompt_path = predictor_prompt_path
        self.stage1_prompt_path = stage1_prompt_path
        self.stage2_prompt_path = stage2_prompt_path
        self.task_type = task_type
        self.top_k = top_k
        self.profile_temperature = profile_temperature
        self.predict_temperature = predict_temperature
        self.max_profile_tokens = max_profile_tokens

    # ─────────────── profiler / predictor bridges ───────────────

    async def _profile(self, passages: Sequence[str], post: str) -> str:
        if isinstance(self.profiler, OpenRouterProfiler):
            return await self.profiler.generate(
                self.profiler_prompt_path,
                list(passages),
                post=post,
                temperature=self.profile_temperature,
                max_tokens=self.max_profile_tokens,
            )
        if isinstance(self.profiler, LocalProfiler):
            return await asyncio.to_thread(
                self.profiler.generate,
                self.profiler_prompt_path,
                list(passages),
                post,
                temperature=self.profile_temperature,
                max_tokens=self.max_profile_tokens,
            )
        raise TypeError(f"Unsupported profiler type {type(self.profiler)!r}")

    async def _predict_binary(self, profile: str, post: str, comment: str) -> np.ndarray:
        if hasattr(self.predictor, "get_probs") and asyncio.iscoroutinefunction(self.predictor.get_probs):
            return await self.predictor.get_probs(
                self.predictor_prompt_path,
                temperature=self.predict_temperature,
                user_profile=profile,
                post=post,
                comment=comment,
            )
        return await asyncio.to_thread(
            self.predictor.get_probs,
            self.predictor_prompt_path,
            temperature=self.predict_temperature,
            user_profile=profile,
            post=post,
            comment=comment,
        )

    async def _predict_mcq(
        self,
        profile: str,
        post: str,
        options_block: str,
        *,
        num_options: int,
    ) -> np.ndarray:
        fn = getattr(self.predictor, "get_mcq_probs", None)
        if fn is None:
            raise RuntimeError(
                "predictor has no get_mcq_probs method; this backend does not "
                "support MCQ tasks (OpinionQA)."
            )
        if asyncio.iscoroutinefunction(fn):
            return await fn(
                self.predictor_prompt_path,
                num_options=num_options,
                temperature=self.predict_temperature,
                user_profile=profile,
                post=post,
                options_block=options_block,
            )
        return await asyncio.to_thread(
            fn,
            self.predictor_prompt_path,
            num_options=num_options,
            temperature=self.predict_temperature,
            user_profile=profile,
            post=post,
            options_block=options_block,
        )

    # ─────────────── orchestration ───────────────

    async def run_instance(
        self,
        post_id: str,
        post: str,
        passages: Sequence[str],
        *,
        comments: Sequence[Dict[str, Any]] = (),
        mcq_options: Optional[Sequence[str]] = None,
        mcq_gold_index: Optional[int] = None,
        mcq_options_block: Optional[str] = None,
        precomputed_query: Optional[str] = None,
    ) -> InstanceResult:
        """Run the full pipeline on a single post.

        - ``binary``: pass ``comments = [{"text": ..., "label": 0|1}]``.
        - ``mcq``:    pass ``mcq_options`` (list of option strings, 1-indexed
          gold via ``mcq_gold_index``) and optionally ``mcq_options_block``
          (pre-rendered "1. opt\\n2. opt..." block matching the prompt).
        """
        if precomputed_query is None:
            qg_out = await self.query_generator.generate(
                post=post,
                stage1_prompt=self.stage1_prompt_path,
                stage2_prompt=self.stage2_prompt_path,
            )
            query = qg_out.retrieval_query
            user_focused_question = qg_out.user_focused_question
        else:
            query = precomputed_query
            user_focused_question = ""

        hits = self.retriever.rank(query, list(passages), top_k=self.top_k)
        retrieved_passages = [h.passage for h in hits]
        retrieved_indices = [h.index for h in hits]

        profile = await self._profile(retrieved_passages, post=post)

        if self.task_type == "binary":
            filtered_comments = [c for c in comments if (c.get("text") or "").strip()]
            prob_tasks = [
                self._predict_binary(profile, post, c["text"])
                for c in filtered_comments
            ]
            probs_list = await asyncio.gather(*prob_tasks) if prob_tasks else []
            comment_results: List[CommentPrediction] = []
            for c, probs in zip(filtered_comments, probs_list):
                p_yes = float(probs[1])
                comment_results.append(
                    CommentPrediction(
                        comment=c["text"],
                        label=int(c["label"]),
                        p_yes=p_yes,
                        prediction=int(p_yes >= 0.5),
                    )
                )
            return InstanceResult(
                post_id=post_id,
                query=query,
                user_focused_question=user_focused_question,
                retrieved_indices=retrieved_indices,
                profile=profile,
                task_type="binary",
                comments=comment_results,
            )

        # MCQ path (OpinionQA).
        options = [o.strip() for o in (mcq_options or []) if o and o.strip()]
        if not options:
            raise ValueError(
                f"[{post_id}] MCQ task requires mcq_options to be non-empty."
            )
        if mcq_options_block is None:
            mcq_options_block = "\n".join(
                f"{i}. {opt}" for i, opt in enumerate(options, start=1)
            )
        option_probs = await self._predict_mcq(
            profile, post, mcq_options_block, num_options=len(options),
        )
        predicted_idx = int(np.argmax(option_probs)) + 1  # 1-indexed
        is_correct = (
            bool(predicted_idx == mcq_gold_index) if mcq_gold_index is not None else None
        )
        mcq_result = MCQPrediction(
            options=options,
            gold_index=mcq_gold_index,
            predicted_index=predicted_idx,
            option_probs=[float(p) for p in option_probs],
            is_correct=is_correct,
        )
        return InstanceResult(
            post_id=post_id,
            query=query,
            user_focused_question=user_focused_question,
            retrieved_indices=retrieved_indices,
            profile=profile,
            task_type="mcq",
            mcq=mcq_result,
        )


_PIPELINE_RUNTIME_KEYS = {"prompt", "temperature", "max_tokens"}


def _backend_kwargs(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Strip keys that are consumed by the ``Pipeline`` itself (prompt path,
    temperatures, etc.) so the rest can pass through to the factory."""
    return {k: v for k, v in cfg.items() if k not in _PIPELINE_RUNTIME_KEYS}


def build_pipeline_from_config(config: Dict[str, Any]) -> Pipeline:
    """Build a ``Pipeline`` from a dict like ``configs/inference/pipeline_*.yaml``.

    Required keys:
        query_generator: {backend, model, ...}
        retriever:       {model_name_or_path, max_seq_length, device}
        profiler:        {backend, model, prompt, temperature, max_tokens, ...}
        predictor:       {backend, model, prompt, temperature, ...}

    Optional keys:
        task_type   : "binary" (default — CMV / PRISM) or "mcq" (OpinionQA).
        dataset     : "cmv" / "opinionqa" / "prism" — picks the matching QG
                      prompt pair via ``recap.query_generator.prompt_paths_for``.
        qg_prompts  : {stage1, stage2} — explicit overrides for QG prompts.
        top_k       : int, default 5.
    """
    from recap.predictor import create_predictor

    qg_cfg = config["query_generator"]
    query_generator = create_query_generator(**_backend_kwargs(qg_cfg))

    retriever_cfg = config["retriever"]
    retriever = BGERetriever(
        model_name_or_path=retriever_cfg.get("model_name_or_path", "BAAI/bge-m3"),
        max_seq_length=retriever_cfg.get("max_seq_length", 8192),
        device=retriever_cfg.get("device"),
    )

    prof_cfg = config["profiler"]
    profiler = create_profiler(**_backend_kwargs(prof_cfg))

    pred_cfg = config["predictor"]
    predictor = create_predictor(**_backend_kwargs(pred_cfg))

    # Resolve QG prompts: explicit override > per-dataset default > CMV default.
    qg_prompts_cfg = config.get("qg_prompts") or {}
    dataset = (config.get("dataset") or "cmv").strip().lower()
    default_stage1, default_stage2 = prompt_paths_for(dataset)
    stage1_prompt = str(qg_prompts_cfg.get("stage1") or default_stage1)
    stage2_prompt = str(qg_prompts_cfg.get("stage2") or default_stage2)

    return Pipeline(
        query_generator=query_generator,
        retriever=retriever,
        profiler=profiler,
        predictor=predictor,
        profiler_prompt_path=prof_cfg["prompt"],
        predictor_prompt_path=pred_cfg["prompt"],
        stage1_prompt_path=stage1_prompt,
        stage2_prompt_path=stage2_prompt,
        task_type=str(config.get("task_type", "binary")),
        top_k=int(config.get("top_k", 5)),
        profile_temperature=float(prof_cfg.get("temperature", 0.0)),
        predict_temperature=float(pred_cfg.get("temperature", 0.0)),
        max_profile_tokens=int(prof_cfg.get("max_tokens", 1024)),
    )
