"""End-to-end check against a running stack (used by CI after `docker compose up`).

    python scripts/smoke_test.py --base http://localhost:8000

Uploads two locked-test photos through the real queue and worker, waits for
the results and checks they match the saved model outputs.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "demo" / "samples"


def request(url: str, data: bytes | None = None, headers: dict | None = None) -> dict:
    req = urllib.request.Request(url, data=data, headers=headers or {})
    with urllib.request.urlopen(req, timeout=30) as res:
        return json.loads(res.read())


def upload(base: str, photo: Path, bin_id: str) -> dict:
    boundary = uuid.uuid4().hex
    parts = [
        f'--{boundary}\r\nContent-Disposition: form-data; name="bin_id"\r\n\r\n{bin_id}\r\n'.encode(),
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{photo.name}"\r\n'
        "Content-Type: image/jpeg\r\n\r\n".encode() + photo.read_bytes() + b"\r\n",
        f"--{boundary}--\r\n".encode(),
    ]
    return request(f"{base}/v1/checks", b"".join(parts), {"Content-Type": f"multipart/form-data; boundary={boundary}"})


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="http://localhost:8000")
    args = p.parse_args()

    for _ in range(60):
        try:
            if request(f"{args.base}/readyz")["status"] == "ready":
                break
        except Exception:
            pass
        time.sleep(2)
    else:
        sys.exit("API never became ready")

    manifest = json.loads((SAMPLES / "manifest.json").read_text())
    picks = [s for s in manifest["samples"] if s["id"] in ("locked-002", "locked-021")]
    for sample in picks:
        check = upload(args.base, SAMPLES / sample["photo"], "cafeteria")
        for _ in range(60):
            check = request(f"{args.base}/v1/checks/{check['id']}")
            if check["status"] in ("done", "failed"):
                break
            time.sleep(1)
        assert check["status"] == "done", check
        # the saved prediction's non-organic pixel count must come back unchanged through the whole stack
        expected = int((np.asarray(Image.open(SAMPLES / sample["mask"])) == 2).sum())
        assert check["non_organic_px"] == expected, (check["non_organic_px"], expected)
        print(f"ok {sample['id']}: {check['decision']}, {check['pieces_total']} items, {check['total_ms']} ms")

    stats = request(f"{args.base}/v1/stats")
    assert stats["checks_total"] >= len(picks)
    print("smoke test passed")


if __name__ == "__main__":
    main()
