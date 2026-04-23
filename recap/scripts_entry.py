"""Console-script entry points declared in ``pyproject.toml``.

These wrap the actual CLIs under ``scripts/`` so users can run e.g.
``recap-train-profiler --help`` after ``pip install -e .``.
"""
from pathlib import Path

from recap.bootstrap.profile_preferences import main as _profile_preferences_main
from recap.bootstrap.qg_candidates import main as _qg_candidates_main
from recap.bootstrap.query_preferences import main as _query_preferences_main
from recap.training.profiler_dpo import main as _profiler_dpo_main
from recap.training.query_generator_dpo import main as _query_generator_dpo_main
from recap.training.retriever_finetune import main as _retriever_finetune_main
from recap.training.utility_scoring import main as _utility_scoring_main


def _run_script(script_name: str) -> None:
    import runpy
    script = Path(__file__).resolve().parents[1] / "scripts" / script_name
    runpy.run_path(str(script), run_name="__main__")


def train_profiler() -> None:
    _profiler_dpo_main()


def train_query_generator() -> None:
    _query_generator_dpo_main()


def train_retriever() -> None:
    _retriever_finetune_main()


def score_utility() -> None:
    _utility_scoring_main()


def generate_qg_candidates() -> None:
    _qg_candidates_main()


def build_profile_preferences() -> None:
    _profile_preferences_main()


def build_query_preferences() -> None:
    _query_preferences_main()


def run_pipeline() -> None:
    _run_script("run_pipeline.py")


def evaluate_end_to_end() -> None:
    _run_script("eval_end_to_end.py")


def evaluate_retrieval() -> None:
    _run_script("eval_retrieval.py")


def evaluate_grid() -> None:
    _run_script("eval_grid.py")


def prepare_cmv() -> None:
    _run_script("prepare_cmv.py")
