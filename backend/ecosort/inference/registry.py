from __future__ import annotations

from functools import lru_cache

from ..config import get_settings
from .base import Predictor


def build_predictor(backend: str, *, checkpoint_dir: str, device: str, mode: str, replay_dir: str) -> Predictor:
    if backend == "mask2former":
        from .mask2former import Mask2FormerPredictor

        return Mask2FormerPredictor(checkpoint_dir, device=device, mode=mode)
    if backend == "replay":
        from .replay import ReplayPredictor

        return ReplayPredictor(replay_dir)
    if backend == "stub":
        from .stub import StubPredictor

        return StubPredictor()
    raise ValueError(f"Unknown MODEL_BACKEND {backend!r}; use mask2former, replay or stub")


@lru_cache(maxsize=1)
def get_predictor() -> Predictor:
    """One model per process. The worker loads it once at start-up."""
    s = get_settings()
    return build_predictor(
        s.model_backend, checkpoint_dir=s.checkpoint_dir, device=s.device, mode=s.inference_mode, replay_dir=s.replay_dir
    )
