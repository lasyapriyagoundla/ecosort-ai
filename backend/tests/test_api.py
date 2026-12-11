"""API tests: upload -> result -> review -> dashboard, through the real FastAPI app.

Runs with SQLite, no Redis (checks run as background tasks) and the stub model.
"""

from __future__ import annotations

import dataclasses
import io

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("fastapi")
pytest.importorskip("sqlalchemy")

from fastapi.testclient import TestClient  # noqa: E402

from ecosort.api import main as api  # noqa: E402
from ecosort.config import get_settings  # noqa: E402


def photo(blue_patch: bool) -> bytes:
    rgb = np.full((648, 1152, 3), 30, dtype=np.uint8)
    rgb[200:400, 200:500] = (40, 200, 60)  # "organic" for the stub
    if blue_patch:
        rgb[300:350, 700:800] = (20, 40, 230)  # "non-organic" for the stub: 5,000 px
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture(scope="module")
def client():
    with TestClient(api.app) as c:
        yield c


def upload(client, data: bytes, **form):
    return client.post("/v1/checks", files={"file": ("bin.png", data, "image/png")}, data=form)


def test_health(client):
    assert client.get("/healthz").json()["status"] == "ok"
    assert client.get("/readyz").status_code == 200


def test_seeded_bins(client):
    ids = {b["id"] for b in client.get("/v1/bins").json()}
    assert {"hostel-kitchen", "cafeteria", "restaurant-kitchen", "compost-intake"} <= ids


def test_user_bins_can_be_renamed_and_deleted(client):
    made = client.post("/v1/bins", json={"id": "block-c-ab12", "name": "Block C"})
    assert made.status_code == 201
    assert client.patch("/v1/bins/block-c-ab12", json={"name": "Block C, 2nd floor"}).json()["name"] == "Block C, 2nd floor"
    check_id = upload(client, photo(True), bin_id="block-c-ab12").json()["id"]
    assert client.delete("/v1/bins/block-c-ab12").status_code == 204
    assert "block-c-ab12" not in {b["id"] for b in client.get("/v1/bins").json()}
    assert client.get(f"/v1/checks/{check_id}").json()["bin_id"] is None  # the check keeps its result
    assert client.delete("/v1/bins/block-c-ab12").status_code == 404


def test_built_in_bins_are_read_only(client):
    assert client.patch("/v1/bins/cafeteria", json={"name": "x"}).status_code == 403
    assert client.delete("/v1/bins/cafeteria").status_code == 403


def test_contaminated_photo_end_to_end(client):
    r = upload(client, photo(True), bin_id="cafeteria")
    assert r.status_code == 202
    check_id = r.json()["id"]

    body = client.get(f"/v1/checks/{check_id}").json()
    assert body["status"] == "done"
    assert body["decision"] == "contaminated"
    assert body["pieces_total"] == 1
    assert body["non_organic_px"] == 5000
    assert body["result"]["pieces"][0]["bbox"] == [700, 300, 100, 50]
    assert body["rule_version"] == "rule-v2-oof-tuned"

    overlay = client.get(body["links"]["overlay"])
    assert overlay.status_code == 200 and overlay.headers["content-type"] == "image/png"
    mask = Image.open(io.BytesIO(client.get(body["links"]["mask"]).content))
    assert mask.size == (1152, 648)


def test_clean_photo(client):
    body = client.get(f"/v1/checks/{upload(client, photo(False)).json()['id']}").json()
    assert body["decision"] == "clean" and body["pieces_total"] == 0


def test_review_loop_and_stats(client):
    check_id = upload(client, photo(True), bin_id="hostel-kitchen").json()["id"]
    queue_ids = [c["id"] for c in client.get("/v1/review-queue").json()["items"]]
    assert check_id in queue_ids

    r = client.post(f"/v1/checks/{check_id}/review", json={"verdict": "false_alarm", "reviewer": "test"})
    assert r.status_code == 200 and r.json()["review"]["verdict"] == "false_alarm"
    assert check_id not in [c["id"] for c in client.get("/v1/review-queue").json()["items"]]

    stats = client.get("/v1/stats").json()
    assert stats["reviews"]["false_alarm"] >= 1
    assert any(b["bin_id"] == "hostel-kitchen" for b in stats["by_bin"])


def test_filters(client):
    items = client.get("/v1/checks", params={"decision": "clean"}).json()["items"]
    assert items and all(c["decision"] == "clean" for c in items)


@pytest.mark.parametrize(
    ("data", "form", "status"),
    [(b"hello", {}, 422), (None, {"bin_id": "no-such-bin"}, 404)],
)
def test_bad_requests(client, data, form, status):
    assert upload(client, data or photo(True), **form).status_code == status


def test_too_large(client, monkeypatch):
    small = dataclasses.replace(get_settings(), max_upload_mb=1)
    monkeypatch.setattr(api, "get_settings", lambda: small)
    assert upload(client, b"0" * (1024 * 1024 + 10)).status_code == 413


def test_api_key_protects_writes(client, monkeypatch):
    locked = dataclasses.replace(get_settings(), api_key="s3cret")
    monkeypatch.setattr(api, "get_settings", lambda: locked)
    assert upload(client, photo(True)).status_code == 401
    ok = client.post("/v1/checks", files={"file": ("b.png", photo(True), "image/png")}, headers={"X-API-Key": "s3cret"})
    assert ok.status_code == 202
    assert client.get("/v1/bins").status_code == 200  # reads stay open


def test_unknown_check(client):
    assert client.get("/v1/checks/doesnotexist").status_code == 404
    assert client.post("/v1/checks/doesnotexist/review", json={"verdict": "confirmed"}).status_code == 404


def test_model_and_metrics(client):
    model = client.get("/v1/model").json()
    assert model["serving"]["rule"]["flag_at_px"] == 450
    assert model["active"]["locked_test"]["mIoU_3class"] == 96.41
    assert "ecosort_checks_total" in client.get("/metrics").text


def test_demo_samples(client):
    samples = client.get("/v1/demo/samples").json()
    assert len(samples) == 67
    assert client.get(f"/v1/demo/samples/{samples[0]['id']}.jpg").headers["content-type"] == "image/jpeg"
