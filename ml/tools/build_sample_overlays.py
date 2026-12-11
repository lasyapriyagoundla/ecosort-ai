"""Pre-render the result overlay of each demo sample for the website's galleries.

Uses the same post-processing and rule as the server (backend/ecosort/core), so the thumbnails match what a
check would show. Writes, next to each sample photo in frontend/public/samples/:
    <id>_overlay.jpg   photo with organic / non-organic tint, boxes and pick points
and one summary file:
    results.json       {id: {decision, pieces_total, non_organic_pct, non_organic_px}}

    python ml/tools/build_sample_overlays.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from ecosort.core.decision import ContaminationRule  # noqa: E402
from ecosort.core.postprocess import render_overlay, summarize  # noqa: E402
from ecosort.core.preprocess import to_model_input  # noqa: E402

SAMPLES = ROOT / "frontend/public/samples"


def main() -> None:
    rule = ContaminationRule()
    manifest = json.loads((SAMPLES / "manifest.json").read_text())["samples"]
    results: dict[str, dict] = {}
    for s in manifest:
        rgb = to_model_input(np.asarray(Image.open(SAMPLES / s["photo"]).convert("RGB"), dtype=np.uint8))
        mask = np.asarray(Image.open(SAMPLES / s["mask"]), dtype=np.uint8)
        summary = summarize(mask)
        overlay = render_overlay(rgb, mask, summary.pieces)
        Image.fromarray(overlay).save(SAMPLES / f"{s['id']}_overlay.jpg", quality=82, optimize=True)
        results[s["id"]] = {
            "decision": rule.decide(summary.non_organic_px).value,
            "pieces_total": summary.pieces_total,
            "non_organic_pct": summary.shares_pct["non_organic"],
            "non_organic_px": summary.non_organic_px,
        }
    (SAMPLES / "results.json").write_text(json.dumps(results, indent=1))
    counts: dict[str, int] = {}
    for r in results.values():
        counts[r["decision"]] = counts.get(r["decision"], 0) + 1
    print(f"wrote {len(results)} overlays and results.json", counts)


if __name__ == "__main__":
    main()
