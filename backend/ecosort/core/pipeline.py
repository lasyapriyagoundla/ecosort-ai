"""One photo in, one complete result out. No database, no web framework.

The API (inline mode) and the queue worker both call `run_check`, so the
logic that produces a result lives in exactly one place and is unit-tested.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from ..inference.base import Predictor
from .decision import ContaminationRule, Decision, advice
from .postprocess import MaskSummary, encode_png, render_overlay, summarize
from .preprocess import aspect_warning, decode_image, encode_jpeg, to_model_input


@dataclass
class CheckOutput:
    decision: Decision
    advice: str
    summary: MaskSummary
    non_organic_p995: float | None
    original_size: tuple[int, int]  # width, height of the uploaded photo
    aspect_warning: bool
    model_version: str
    inference_mode: str
    rule: dict
    timings_ms: dict[str, float]
    photo_jpeg: bytes  # the 1152 x 648 model input, so overlays line up
    overlay_png: bytes
    mask_png: bytes

    def result_dict(self) -> dict:
        return {
            "decision": self.decision.value,
            "advice": self.advice,
            **self.summary.to_dict(),
            "non_organic_p995": self.non_organic_p995,
            "original_size": list(self.original_size),
            "aspect_warning": self.aspect_warning,
            "model_version": self.model_version,
            "inference_mode": self.inference_mode,
            "rule": self.rule,
            "timings_ms": self.timings_ms,
        }


def run_check(image_bytes: bytes, predictor: Predictor, rule: ContaminationRule) -> CheckOutput:
    t0 = time.perf_counter()
    rgb_full = decode_image(image_bytes)
    warn = aspect_warning(rgb_full)
    rgb = to_model_input(rgb_full)
    t1 = time.perf_counter()

    pred = predictor.predict(rgb)
    t2 = time.perf_counter()

    summary = summarize(pred.mask, pred.probs_non_organic)
    decision = rule.decide(summary.non_organic_px)
    overlay = render_overlay(rgb, pred.mask, summary.pieces)
    outputs = (encode_jpeg(rgb), encode_png(overlay), encode_png(pred.mask))
    t3 = time.perf_counter()

    timings = {
        "preprocess": round(1000 * (t1 - t0), 1),
        **pred.timings_ms,
        "predict_total": round(1000 * (t2 - t1), 1),
        "postprocess": round(1000 * (t3 - t2), 1),
        "total": round(1000 * (t3 - t0), 1),
    }
    return CheckOutput(
        decision=decision,
        advice=advice(decision, summary.pieces_total),
        summary=summary,
        non_organic_p995=pred.non_organic_p995,
        original_size=(int(rgb_full.shape[1]), int(rgb_full.shape[0])),
        aspect_warning=warn,
        model_version=pred.model_version,
        inference_mode=pred.mode,
        rule=rule.to_dict(),
        timings_ms=timings,
        photo_jpeg=outputs[0],
        overlay_png=outputs[1],
        mask_png=outputs[2],
    )
