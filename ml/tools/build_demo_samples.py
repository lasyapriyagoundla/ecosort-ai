"""Build demo/samples/ from the evaluation outputs of the training notebook.

Inputs (from the results zip):
  test_evaluation/all_test_sample_panels/test_###_<id>.png  4-column panels; column 1 is the photo
  test_evaluation/all_test_sample_panels/mask_###_<id>.png  saved 5-fold ensemble prediction (1152 x 648)
  test_evaluation/test_ensemble_per_image_metrics.csv       per-photo scores

The panel photo is about 434 x 244 px, so the demo photo is upscaled to
1152 x 648. The mask is the full-resolution saved prediction.
Usage: python ml/tools/build_demo_samples.py <results_dir> <out_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))
from ecosort.inference.replay import thumbnail  # noqa: E402

PHOTO_BOX = (13, 181, 447, 425)  # left, top, right, bottom of column 1 in every panel


def main(results: Path, out: Path) -> None:
    panels = results / "test_evaluation" / "all_test_sample_panels"
    metrics = pd.read_csv(results / "test_evaluation" / "test_ensemble_per_image_metrics.csv").set_index("image_id")
    out.mkdir(parents=True, exist_ok=True)
    samples, thumbs = [], []
    for panel in sorted(panels.glob("test_*.png")):
        num, image_id = panel.stem[5:8], panel.stem[9:]
        mask_src = panels / f"mask_{num}_{image_id}.png"
        mask = np.asarray(Image.open(mask_src), dtype=np.uint8)
        assert mask.shape == (648, 1152) and mask.max() <= 2
        photo = Image.open(panel).convert("RGB").crop(PHOTO_BOX).resize((1152, 648), Image.Resampling.LANCZOS)
        row = metrics.loc[image_id]
        assert int((mask == 2).sum()) == int(row["pred_nonorg_px"]), image_id
        sid = f"locked-{num}"
        photo.save(out / f"{sid}.jpg", quality=88, optimize=True)
        Image.fromarray(mask).save(out / f"{sid}_mask.png", optimize=True)
        thumbs.append(thumbnail(np.asarray(Image.open(out / f"{sid}.jpg").convert("RGB"))))
        samples.append({
            "id": sid,
            "image_id": image_id.replace("%3A", ":"),
            "photo": f"{sid}.jpg",
            "mask": f"{sid}_mask.png",
            "img_type": row["img_type"],
            "truth_has_non_organic": bool(row["has_non_organic"]),
            "truth_non_organic_px": int(row["gt_nonorg_px"]),
            "non_organic_p995": float(row["nonorg_prob_p995"]),
            "IoU_nonorg": float(row["IoU_nonorg"]),
            "mIoU_3class": float(row["mIoU_3class"]),
        })
    closest = min(float(np.abs(a - b).mean()) for i, a in enumerate(thumbs) for b in thumbs[i + 1:])
    manifest = {
        "model_version": "replay:5fold-ensemble-locked-test",
        "source": "Saved predictions of Mask2Former Swin-L (5-fold ensemble) on the 67 locked-test photos",
        "min_pairwise_thumbnail_distance": round(closest, 3),
        "samples": samples,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(len(samples), "samples; closest pair of different photos:", round(closest, 3))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
