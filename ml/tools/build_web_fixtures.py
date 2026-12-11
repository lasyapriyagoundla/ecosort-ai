"""Expected post-processing answers from the Python code, for the website's parity test.

Writes frontend/src/lib/__fixtures__/pipeline_cases.json: each of the 67 saved masks as run-length
pairs [value, count] plus what backend/ecosort/core computes for it.
    python ml/tools/build_web_fixtures.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from ecosort.core.decision import ContaminationRule  # noqa: E402
from ecosort.core.postprocess import summarize  # noqa: E402


def rle(flat: np.ndarray) -> list[int]:
    change = np.flatnonzero(np.diff(flat)) + 1
    starts = np.concatenate([[0], change])
    lengths = np.diff(np.concatenate([starts, [flat.size]]))
    return [int(v) for pair in zip(flat[starts], lengths) for v in pair]


samples = json.loads((ROOT / "demo/samples/manifest.json").read_text())["samples"]
cases = []
for s in samples:
    mask = np.asarray(Image.open(ROOT / "demo/samples" / s["mask"]), dtype=np.uint8)
    su = summarize(mask)
    cases.append({
        "id": s["id"], "rle": rle(mask.ravel()),
        "expected": {"shares_pct": su.shares_pct, "non_organic_px": su.non_organic_px, "pieces_total": su.pieces_total,
                     "decision": ContaminationRule().decide(su.non_organic_px).value,
                     "pieces": [{"area_px": p.area_px, "bbox": list(p.bbox), "pick_point": list(p.pick_point),
                                 "share_of_photo_pct": p.share_of_photo_pct} for p in su.pieces]},
    })
out = ROOT / "frontend/src/lib/__fixtures__/pipeline_cases.json"
out.write_text(json.dumps(cases, separators=(",", ":")))
print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB, {len(cases)} cases)")
