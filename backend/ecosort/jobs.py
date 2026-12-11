"""The unit of work: run one stored photo through the model and save the result.

Runs inside the GPU worker (Redis queue) or, when REDIS_URL is not set, in the
API process after the response is sent (handy for tests and a laptop demo).
"""

from __future__ import annotations

import logging

from .config import get_settings
from .core.decision import ContaminationRule
from .core.pipeline import run_check
from .core.preprocess import InvalidImage
from .db.models import Check, utcnow
from .db.session import session_scope
from .inference.base import UnknownImage
from .inference.registry import get_predictor
from .observability import CHECK_FAILURES, CHECKS, INFERENCE_SECONDS, P995_SCORE
from .storage import LocalStorage

log = logging.getLogger("ecosort.jobs")


def get_rule() -> ContaminationRule:
    s = get_settings()
    return ContaminationRule(clean_below_px=s.rule_clean_below_px, flag_at_px=s.rule_flag_at_px)


def process_check(check_id: str) -> str:
    storage = LocalStorage(get_settings().storage_dir)
    with session_scope() as db:
        check = db.get(Check, check_id)
        if check is None:
            raise LookupError(f"check {check_id} not found")
        if check.status == "done":  # idempotent: a retried job does nothing
            return check.status
        check.status = "running"
        upload_key = check.key("upload")

    try:
        out = run_check(storage.get(upload_key), get_predictor(), get_rule())
    except (InvalidImage, UnknownImage) as exc:
        _fail(check_id, str(exc), type(exc).__name__)
        return "failed"
    except Exception as exc:  # unexpected: keep the message short, log the trace
        log.exception("check failed", extra={"check_id": check_id})
        _fail(check_id, "Internal error while analysing the photo.", type(exc).__name__)
        raise

    with session_scope() as db:
        check = db.get(Check, check_id)
        storage.put(check.key("photo.jpg"), out.photo_jpeg)
        storage.put(check.key("overlay.png"), out.overlay_png)
        storage.put(check.key("mask.png"), out.mask_png)
        s = out.summary
        check.status = "done"
        check.finished_at = utcnow()
        check.decision = out.decision.value
        check.advice = out.advice
        check.non_organic_px = s.non_organic_px
        check.non_organic_pct = s.shares_pct["non_organic"]
        check.organic_pct = s.shares_pct["organic"]
        check.pieces_total = s.pieces_total
        check.non_organic_p995 = out.non_organic_p995
        check.aspect_warning = out.aspect_warning
        check.model_version = out.model_version
        check.inference_mode = out.inference_mode
        check.rule_version = out.rule["version"]
        check.total_ms = out.timings_ms["total"]
        check.result = out.result_dict()
        CHECKS.labels(out.decision.value, check.source, check.bin_id or "none").inc()

    INFERENCE_SECONDS.labels(out.inference_mode).observe(out.timings_ms["predict_total"] / 1000)
    if out.non_organic_p995 is not None:
        P995_SCORE.observe(out.non_organic_p995)
    log.info("check done", extra={"check_id": check_id, "ms": out.timings_ms["total"]})
    return "done"


def _fail(check_id: str, message: str, reason: str) -> None:
    CHECK_FAILURES.labels(reason).inc()
    with session_scope() as db:
        check = db.get(Check, check_id)
        check.status = "failed"
        check.error = message
        check.finished_at = utcnow()
