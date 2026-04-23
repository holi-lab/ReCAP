from recap.predictor.predictor import (
    LocalPredictor,
    OpenRouterPredictor,
    create_predictor,
)

__all__ = ["LocalPredictor", "OpenRouterPredictor", "create_predictor"]

DEFAULT_PROMPTS = {
    "with_profile": "with_profile.yaml",          # Appendix B.1
    "retrieval_only": "retrieval_only.yaml",      # Appendix B.2
    "no_personalization": "no_personalization.yaml",  # Appendix B.3
}
