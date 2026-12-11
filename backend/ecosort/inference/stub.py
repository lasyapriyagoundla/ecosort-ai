"""A colour rule used only by the automated tests. It is not a model.

Bright blue-ish pixels become "non-organic", green-ish pixels "organic", the
rest background. It lets the API tests run in CI in milliseconds with no
weights and no GPU.
"""

from __future__ import annotations

import numpy as np

from .base import Prediction


class StubPredictor:
    name = "stub"
    version = "stub-colour-rule"

    def predict(self, rgb: np.ndarray) -> Prediction:
        r, g, b = (rgb[..., i].astype(np.int16) for i in range(3))
        mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
        mask[(g > r + 20) & (g > b + 20)] = 1
        mask[(b > r + 40) & (b > g + 40)] = 2
        return Prediction(mask=mask, probs_non_organic=None, non_organic_p995=None,
                          model_version=self.version, mode="stub", timings_ms={"model": 0.0})

    def info(self) -> dict:
        return {"backend": "stub", "name": self.name, "version": self.version, "mode": "stub",
                "note": "Test-only colour rule, not a model."}
