"""Prometheus metrics and JSON logs.

What is watched in production, and why:
  * request latency and errors: is the service up and fast?
  * inference latency per mode: is the GPU keeping up?
  * decisions per bin: a bin whose flag rate jumps needs attention (or the camera moved)
  * reviewer verdicts: the share of flags people confirm is the live precision
  * non-organic p99.5 score: its distribution drifting means new conditions (lighting, bins)
"""

from __future__ import annotations

import json
import logging
import sys
import time

from prometheus_client import Counter, Gauge, Histogram

REQUESTS = Counter("ecosort_http_requests_total", "HTTP requests", ["method", "route", "status"])
REQUEST_SECONDS = Histogram(
    "ecosort_http_request_seconds", "HTTP request latency", ["method", "route"],
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10),
)
CHECKS = Counter("ecosort_checks_total", "Finished checks", ["decision", "source", "bin_id"])
CHECK_FAILURES = Counter("ecosort_check_failures_total", "Checks that failed", ["reason"])
INFERENCE_SECONDS = Histogram(
    "ecosort_inference_seconds", "Model time per photo", ["mode"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 1.5, 2, 3, 5, 8, 13),
)
P995_SCORE = Histogram(
    "ecosort_non_organic_p995", "Image-level non-organic score (drift signal)",
    buckets=(0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99, 1.0),
)
REVIEWS = Counter("ecosort_reviews_total", "Reviewer verdicts", ["verdict"])
QUEUE_DEPTH = Gauge("ecosort_queue_depth", "Checks waiting for the worker")


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        data = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created)),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        for key in ("request_id", "check_id", "route", "status", "ms"):
            if hasattr(record, key):
                data[key] = getattr(record, key)
        if record.exc_info:
            data["error"] = self.formatException(record.exc_info)
        return json.dumps(data)


def setup_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level)
