"""Load test: many cameras uploading while people browse the dashboard.

    locust -f loadtest/locustfile.py --host http://localhost:8000

Two kinds of users:
  * Camera: uploads a locked-test photo every 5-15 s (a lid closing), then
    polls until the result is ready, and records the full photo-to-result time
    as "camera photo -> result" in the report.
  * Viewer: opens the dashboard, history and review queue.

In demo mode (MODEL_BACKEND=replay) this measures the API, queue, database
and storage. With the GPU worker it measures the real end-to-end latency;
one T4 handles about 0.75 photos per second in accurate mode.
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

from locust import HttpUser, between, events, task

SAMPLES = Path(__file__).resolve().parents[1] / "demo" / "samples"
MANIFEST = json.loads((SAMPLES / "manifest.json").read_text())["samples"]
PHOTOS = [(s["id"], (SAMPLES / s["photo"]).read_bytes()) for s in MANIFEST]
BINS = ["hostel-kitchen", "cafeteria", "restaurant-kitchen", "compost-intake"]


class Camera(HttpUser):
    weight = 3
    wait_time = between(5, 15)

    @task
    def send_photo(self) -> None:
        sample_id, data = random.choice(PHOTOS)
        start = time.perf_counter()
        with self.client.post(
            "/v1/checks",
            files={"file": (f"{sample_id}.jpg", data, "image/jpeg")},
            data={"bin_id": random.choice(BINS), "source": "camera"},
            name="POST /v1/checks",
            catch_response=True,
        ) as res:
            if res.status_code != 202:
                res.failure(f"upload returned {res.status_code}")
                return
            check_id = res.json()["id"]
        body: dict = {"status": "queued"}
        for _ in range(120):
            body = self.client.get(f"/v1/checks/{check_id}", name="GET /v1/checks/[id] (poll)").json()
            if body["status"] in ("done", "failed"):
                break
            time.sleep(0.5)
        events.request.fire(
            request_type="E2E",
            name="camera photo -> result",
            response_time=(time.perf_counter() - start) * 1000,
            response_length=0,
            exception=None if body["status"] == "done" else Exception(body.get("error") or "not finished"),
            context={},
        )


class Viewer(HttpUser):
    weight = 1
    wait_time = between(2, 6)

    @task(3)
    def dashboard(self) -> None:
        self.client.get("/v1/stats")

    @task(2)
    def history(self) -> None:
        self.client.get("/v1/checks?limit=50")

    @task(1)
    def review_queue(self) -> None:
        self.client.get("/v1/review-queue")
