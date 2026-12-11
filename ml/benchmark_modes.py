"""Speed against accuracy for the three inference modes, on the locked test.

    python ml/benchmark_modes.py --data /path/to/dataset --checkpoint checkpoints/fold_0

For each mode (accurate, standard, fast) it runs the 67 locked-test photos,
then reports mIoU, non-organic IoU, the contamination rule's sensitivity and
specificity, and the median model time. Results go to
ml/results/benchmark_modes.json and replace the "Not measured yet" cells in
the model card. GPU strongly recommended.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(ROOT / "backend"))

from reproduce_locked_test import run  # noqa: E402

from ecosort.core.decision import ContaminationRule, Decision  # noqa: E402


def rule_rates(per_image: pd.DataFrame) -> dict:
    rule = ContaminationRule()
    df = per_image[per_image["img_type"] != "empty_background"]
    flagged = df["pred_nonorg_px"].map(lambda px: rule.decide(int(px)) is Decision.CONTAMINATED)
    dirty = df["has_non_organic"] == 1
    return {
        "sensitivity_pct": round(100 * (flagged & dirty).sum() / dirty.sum(), 2),
        "specificity_pct": round(100 * (~flagged & ~dirty).sum() / (~dirty).sum(), 2),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--checkpoint", default=ROOT / "checkpoints" / "fold_0", type=Path)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    results = {}
    for mode in ("accurate", "standard", "fast"):
        scores = run(args.data, args.checkpoint, mode, args.device)
        per_image = pd.read_csv(ROOT / "ml" / "results" / f"fold0_locked_test_per_image_{mode}.csv")
        results[mode] = {**scores, **rule_rates(per_image)}
        print(mode, results[mode])
    (ROOT / "ml" / "results" / "benchmark_modes.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
