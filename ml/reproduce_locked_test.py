"""Proves the deployed code gives the reported scores.

Runs the service's own pipeline (decode -> resize -> Mask2FormerPredictor ->
argmax) on the 67 locked-test photos and compares with the notebook:
fold_0 mIoU 96.41%, non-organic IoU 92.75%. If preprocessing, the model port
or a library upgrade changes the output, this fails.

    python ml/reproduce_locked_test.py --data /path/to/TUW_2024-SmartTrashCan_Organic_Waste_Dataset \
        --checkpoint checkpoints/fold_0 [--mode accurate] [--device cuda]

It also writes ml/results/fold0_locked_test_per_image.csv, which gives the
fold_0 pixel counts needed to re-check the contamination rule on the model the
service actually runs. Takes about 2 minutes on a T4 (67 x 1.3 s).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from ecosort.core import metrics  # noqa: E402
from ecosort.core.preprocess import decode_image, to_model_input  # noqa: E402
from ecosort.inference.mask2former import Mask2FormerPredictor  # noqa: E402

EXPECTED = {"accurate": {"mIoU_3class": 96.41, "IoU_nonorg": 92.75}}
TOLERANCE = 0.05  # percentage points; FP16 and library versions can move the last digit


def parse_labelmap(data_root: Path) -> dict[tuple[int, int, int], int]:
    """CVAT labelmap -> {(R, G, B): class id}, as in notebook cell 2. Empty if none is found."""
    found = sorted(data_root.rglob("*labelmap*"))
    mapping: dict[tuple[int, int, int], int] = {}
    if not found:
        return mapping
    for line in found[0].read_text(errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if ":" in line:
            parts = line.split(":")
            name, values = parts[0].strip().lower(), parts[1].split(",")
        else:
            parts = [x.strip() for x in line.split(",")]
            name, values = parts[0].lower(), parts[1:4]
        rgb = [int(x) for x in values if x.strip().isdigit()]
        if len(rgb) != 3:
            continue
        if any(k in name for k in ("non", "inorg", "dry", "impur")):
            mapping[tuple(rgb)] = 2
        elif any(k in name for k in ("org", "wet", "bio")):
            mapping[tuple(rgb)] = 1
        elif "back" in name or "bg" in name:
            mapping[tuple(rgb)] = 0
    return mapping


def load_truth(mask_path: Path, labelmap: dict[tuple[int, int, int], int]) -> np.ndarray:
    """The dataset's masks, decoded as in the notebook, resized with nearest neighbour."""
    raw = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(mask_path)
    if raw.ndim == 2:
        uniq = sorted(np.unique(raw).tolist())
        if set(uniq) <= {0, 1, 2}:
            gt = raw.astype(np.uint8)
        else:
            gt = np.zeros_like(raw, dtype=np.uint8)
            for i, v in enumerate(uniq[:3]):
                gt[raw == v] = i
    elif labelmap:
        rgb = cv2.cvtColor(raw[:, :, :3], cv2.COLOR_BGR2RGB)
        gt = np.zeros(rgb.shape[:2], dtype=np.uint8)
        for colour, cls in labelmap.items():
            gt[np.all(rgb == np.array(colour, dtype=np.uint8), axis=-1)] = cls
    else:
        rgb = cv2.cvtColor(raw[:, :, :3], cv2.COLOR_BGR2RGB).astype(np.int32)
        non_black = rgb.sum(-1) > 15
        green = non_black & (rgb[..., 1] > rgb[..., 0]) & (rgb[..., 1] >= rgb[..., 2])
        gt = np.zeros(rgb.shape[:2], dtype=np.uint8)
        gt[green] = 1
        gt[non_black & ~green] = 2
    return cv2.resize(gt, (1152, 648), interpolation=cv2.INTER_NEAREST)


def run(data_root: Path, checkpoint: Path, mode: str, device: str) -> dict:
    manifest = pd.read_csv(ROOT / "ml" / "results" / "inputs" / "split_manifest.csv")
    test = manifest[manifest["split"] == "locked_test"]
    predictor = Mask2FormerPredictor(checkpoint, device=device, mode=mode)
    labelmap = parse_labelmap(data_root)
    total = np.zeros((3, 3), dtype=np.int64)
    rows = []
    for _, r in test.iterrows():
        rgb = to_model_input(decode_image((data_root / r["image_path"]).read_bytes()))
        pred = predictor.predict(rgb)
        gt = load_truth(data_root / r["mask_path"], labelmap)
        total += metrics.confusion_matrix(gt, pred.mask)
        rows.append({"image_id": r["image_id"], "img_type": r["img_type"], "has_non_organic": r["has_non_organic"],
                     "pred_nonorg_px": int((pred.mask == 2).sum()), "nonorg_prob_p995": pred.non_organic_p995,
                     "model_ms": pred.timings_ms["model"]})
    per_image = pd.DataFrame(rows)
    per_image.to_csv(ROOT / "ml" / "results" / f"fold0_locked_test_per_image_{mode}.csv", index=False)
    scores = metrics.summary(total)
    scores["median_model_ms"] = round(float(per_image["model_ms"].median()), 1)
    return scores


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, type=Path, help="dataset root holding images/ and masks/")
    p.add_argument("--checkpoint", default=ROOT / "checkpoints" / "fold_0", type=Path)
    p.add_argument("--mode", default="accurate", choices=["accurate", "standard", "fast"])
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    scores = run(args.data, args.checkpoint, args.mode, args.device)
    print(json.dumps(scores, indent=2))
    out = ROOT / "ml" / "results" / f"reproduce_{args.mode}.json"
    out.write_text(json.dumps(scores, indent=2))
    expected = EXPECTED.get(args.mode)
    if expected is None:
        print(f"No reported score for mode {args.mode!r}; recorded in {out} (this fills a 'Not measured yet').")
        return
    for key, want in expected.items():
        got = scores[key]
        status = "OK" if abs(got - want) <= TOLERANCE else "MISMATCH"
        print(f"{status}: {key} = {got} (reported {want})")
        if status != "OK":
            sys.exit(1)


if __name__ == "__main__":
    main()
