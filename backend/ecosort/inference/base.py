from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np


class UnknownImage(LookupError):
    """Replay mode was given a photo it has no saved prediction for."""


@dataclass
class Prediction:
    mask: np.ndarray  # (648, 1152) uint8 class ids
    probs_non_organic: np.ndarray | None  # (648, 1152) float32, or None if not available
    non_organic_p995: float | None  # 99.5th percentile of P(non-organic), the notebook's image score
    model_version: str
    mode: str
    timings_ms: dict[str, float] = field(default_factory=dict)


class Predictor(Protocol):
    name: str
    version: str

    def predict(self, rgb: np.ndarray) -> Prediction:
        """`rgb` is the (648, 1152, 3) uint8 model input."""
        ...

    def info(self) -> dict: ...
