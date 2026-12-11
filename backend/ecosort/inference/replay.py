"""Demo mode: real model outputs without a GPU.

`demo/samples/` holds the 67 locked-test photos together with the masks the
trained model (5-fold ensemble) predicted for them during evaluation. When a
photo is uploaded, a 64 x 36 grey thumbnail is compared with those 67 photos
and the saved prediction of the closest one is returned. Anyone can therefore
run the whole system on a laptop and see genuine model output; photos outside
the set are refused.

Use MODEL_BACKEND=mask2former for real inference on new photos.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .base import Prediction, UnknownImage

# Mean absolute grey-level difference between 64 x 36 thumbnails. Re-saving a
# sample as a JPEG at quality 50 moves it by about 0.22; the two most similar
# different samples are 0.57 apart, so 0.35 accepts re-encodes and nothing else.
MAX_THUMB_DISTANCE = 0.35


def thumbnail(rgb: np.ndarray) -> np.ndarray:
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return cv2.resize(grey, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)


class ReplayPredictor:
    name = "replay"

    def __init__(self, samples_dir: str | Path) -> None:
        self.dir = Path(samples_dir)
        manifest = json.loads((self.dir / "manifest.json").read_text())
        self.version = manifest.get("model_version", "replay")
        self.samples = manifest["samples"]
        self.thumbs = np.stack([
            thumbnail(np.asarray(Image.open(self.dir / s["photo"]).convert("RGB"))) for s in self.samples
        ])

    def _match(self, rgb: np.ndarray) -> dict:
        dist = np.abs(self.thumbs - thumbnail(rgb)[None]).mean(axis=(1, 2))
        best = int(np.argmin(dist))
        if dist[best] > MAX_THUMB_DISTANCE:
            raise UnknownImage(
                "Demo mode only knows the 67 locked-test photos in demo/samples. "
                "Run with MODEL_BACKEND=mask2former to check new photos."
            )
        return self.samples[best]

    def predict(self, rgb: np.ndarray) -> Prediction:
        t0 = time.perf_counter()
        sample = self._match(rgb)
        with Image.open(self.dir / sample["mask"]) as img:
            mask = np.asarray(img.convert("L"), dtype=np.uint8)
        return Prediction(
            mask=mask,
            probs_non_organic=None,
            non_organic_p995=sample.get("non_organic_p995"),
            model_version=self.version,
            mode="replay",
            timings_ms={"model": round(1000 * (time.perf_counter() - t0), 1)},
        )

    def info(self) -> dict:
        return {
            "backend": "replay",
            "name": self.name,
            "version": self.version,
            "mode": "replay",
            "samples": len(self.samples),
            "note": "Saved predictions of the trained model on the 67 locked-test photos.",
        }
