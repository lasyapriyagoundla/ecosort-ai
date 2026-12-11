"""Choose the contamination threshold on development photos, then test it once.

Problem: the notebook's rule ("contaminated if >= 20 pixels are predicted
non-organic") flagged 7 of 18 clean organic photos in the locked test
(specificity 61.11%).

Method (decided before looking at the locked test):
  1. Use only the 383 out-of-fold development photos. Each was predicted by
     the fold model that did not train on it, so the scores are honest.
  2. Try every threshold from 20 to 5,000 pixels in steps of 10.
  3. Keep the thresholds whose sensitivity stays at or above 95%, and pick
     the one with the highest specificity (ties: the smallest threshold).
  4. Photos between the old threshold (20) and the new one go to a person
     ("needs review") instead of being dropped.
  5. Apply the chosen threshold once to the 67 locked-test photos.

Image-level metrics follow the notebook: empty-bin photos are left out.

    python ml/tune_contamination_rule.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
INPUTS = HERE / "results" / "inputs"
OUT = HERE / "results"
OLD_THRESHOLD = 20
MIN_SENSITIVITY = 0.95


def rates(df: pd.DataFrame, threshold: int) -> dict:
    df = df[df["img_type"] != "empty_background"]
    flagged = df["pred_nonorg_px"] >= threshold
    dirty = df["has_non_organic"] == 1
    tp, fn = int((flagged & dirty).sum()), int((~flagged & dirty).sum())
    tn, fp = int((~flagged & ~dirty).sum()), int((flagged & ~dirty).sum())
    return {
        "threshold_px": threshold,
        "tp": tp, "fn": fn, "tn": tn, "fp": fp,
        "sensitivity_pct": round(100 * tp / (tp + fn), 2),
        "specificity_pct": round(100 * tn / (tn + fp), 2),
        "precision_pct": round(100 * tp / max(1, tp + fp), 2),
    }


def three_way(df: pd.DataFrame, low: int, high: int) -> dict:
    """Counts for clean / needs_review / contaminated on all photos (empty bins included)."""
    px = df["pred_nonorg_px"]
    dirty = df["has_non_organic"] == 1
    zone = pd.cut(px, [-1, low - 1, high - 1, float("inf")], labels=["clean", "needs_review", "contaminated"])
    table = pd.crosstab(zone, dirty.map({True: "has_non_organic", False: "no_non_organic"}))
    return {str(k): {str(c): int(v) for c, v in row.items()} for k, row in table.iterrows()}


def main() -> None:
    oof = pd.read_csv(INPUTS / "oof_per_image_metrics.csv")
    test = pd.read_csv(INPUTS / "test_ensemble_per_image_metrics.csv")

    sweep = [rates(oof, t) for t in range(20, 5001, 10)]
    eligible = [r for r in sweep if r["sensitivity_pct"] >= 100 * MIN_SENSITIVITY]
    best = max(eligible, key=lambda r: (r["specificity_pct"], -r["threshold_px"]))
    chosen = best["threshold_px"]

    result = {
        "method": "max OOF specificity with OOF sensitivity >= 95%, steps of 10 px; test used once",
        "chosen_threshold_px": chosen,
        "review_band_px": [OLD_THRESHOLD, chosen - 1],
        "dev_oof_383": {"old_rule": rates(oof, OLD_THRESHOLD), "new_rule": rates(oof, chosen),
                        "three_way": three_way(oof, OLD_THRESHOLD, chosen)},
        "locked_test_67": {"old_rule": rates(test, OLD_THRESHOLD), "new_rule": rates(test, chosen),
                           "three_way": three_way(test, OLD_THRESHOLD, chosen)},
        "caveats": [
            "Development scores come from 5 different fold models; locked-test scores from the 5-fold ensemble. "
            "The service runs fold_0 alone: rerun ml/reproduce_locked_test.py with the checkpoint to confirm.",
            "The locked test has only 18 clean organic photos, so each one moves specificity by 5.6 points.",
            "Pixel counts are on the 1152 x 648 model input.",
        ],
    }
    (OUT / "rule_tuning.json").write_text(json.dumps(result, indent=2))

    old_t, new_t = result["locked_test_67"]["old_rule"], result["locked_test_67"]["new_rule"]
    print(f"chosen threshold: {chosen} px (review band {OLD_THRESHOLD}-{chosen - 1} px)")
    print(f"dev OOF  : sens {result['dev_oof_383']['old_rule']['sensitivity_pct']} -> "
          f"{result['dev_oof_383']['new_rule']['sensitivity_pct']}, spec "
          f"{result['dev_oof_383']['old_rule']['specificity_pct']} -> {result['dev_oof_383']['new_rule']['specificity_pct']}")
    print(f"locked   : sens {old_t['sensitivity_pct']} -> {new_t['sensitivity_pct']}, "
          f"spec {old_t['specificity_pct']} -> {new_t['specificity_pct']} "
          f"(false alarms {old_t['fp']} -> {new_t['fp']} of {old_t['fp'] + old_t['tn']})")
    print("locked three-way:", result["locked_test_67"]["three_way"])

    # Figure for the README: the trade-off on development photos only
    df = pd.DataFrame(sweep)
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    ax.plot(df["threshold_px"], df["sensitivity_pct"], color="#2563EB", lw=2, label="Sensitivity (dirty photos caught)")
    ax.plot(df["threshold_px"], df["specificity_pct"], color="#16A34A", lw=2, label="Specificity (clean photos passed)")
    ax.axvline(OLD_THRESHOLD, color="#98A2B3", ls="--", lw=1)
    ax.axvline(chosen, color="#15202B", ls="--", lw=1)
    ax.axhline(100 * MIN_SENSITIVITY, color="#2563EB", ls=":", lw=1)
    ax.annotate(f"old rule: {OLD_THRESHOLD} px", (OLD_THRESHOLD + 2, 61.5), fontsize=8, color="#475467")
    ax.annotate(f"chosen: {chosen} px", (chosen + 40, 66), fontsize=8, color="#15202B")
    ax.set_xscale("symlog", linthresh=100)
    ax.set_xlim(20, 5000)
    ax.set_ylim(60, 101)
    ax.set_xlabel("Predicted non-organic pixels needed to flag a photo (log scale)")
    ax.set_ylabel("%")
    ax.set_title("Choosing the flag threshold on the 383 development photos only", fontsize=10)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(HERE.parent / "docs" / "images" / "rule_tuning.png")


if __name__ == "__main__":
    main()
