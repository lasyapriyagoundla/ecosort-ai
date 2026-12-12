# Evaluation, failure analysis and limitations

Every number below comes from a file in this repository, named next to it, except the speed and fast-mode accuracy rows,
which come from the developer's Kaggle benchmark run (raw file not in the repo).

## Data and splits

* TU Wien Smart Trash Can organic-waste dataset, 450 photos with pixel masks, resized to 1152 x 648.
* Locked test: 67 photos. Development: 383 photos in 5 grouped folds of 76 / 70 / 70 / 67 / 100
  (`ml/results/inputs/split_manifest.csv`, `fold_ranking_table.csv`).
* Grouping: near-duplicates (dHash distance <= 10) and photos within 90 minutes share a group (`run_config.json`).

## Results

| Model | Evaluation | mIoU (3 classes) | Non-organic IoU | Source file |
|---|---|---|---|---|
| Mask2Former Swin-L | 5-fold grouped CV, mean of 5 folds | 96.12% (95.33 to 96.67) | 92.83% | `fold_ranking_table.csv` |
| Mask2Former Swin-L, fold_0 | locked test, 67 photos | 96.41% | 92.75% | `test_individual_folds_summary.csv` |
| Mask2Former Swin-L, 5-fold ensemble | locked test | 96.42% | 92.69% | `test_ensemble_table_1b_summary_metrics.csv` |

Per-fold locked-test mIoU ranges from 95.13% to 96.41% (mean 95.98%, std 0.51).

### Speed and accuracy of the three modes (fold_0, T4 GPU, 67 locked photos)

| Mode | mIoU | Non-organic IoU | Time per photo |
|---|---|---|---|
| accurate (sliding window + flip) | 96.41% | 92.75% | 1.18 s |
| standard (sliding window) | 96.24% | 92.38% | 0.642 s |
| fast (one 512 x 512 pass) | 94.84% | 89.50% | 0.126 s |
| fast, INT8 ONNX (browser) | 94.74% | 89.25% | not timed on a T4 |

Source: developer's Kaggle T4 benchmark. `ml/benchmark_modes.py` reproduces the accuracy columns. An earlier benchmark file,
`ml/results/inputs/inference_speed_vram_benchmark.csv`, gave 1,332 / 659.5 / 117.1 ms for the same three modes and
4.05 GB peak GPU memory; the 5-fold ensemble took 6,659.9 ms.

On-device INT8 on the 67 locked photos: dirty bins caught 45 of 48, clean bins wrongly flagged 4 of 18.

### Image-level decision (the 450 px rule)

| Locked test, 67 photos | 20 px rule (notebook) | 450 px rule (served) |
|---|---|---|
| Contaminated bins flagged | 47 of 48 (97.92%) | 47 of 48 (97.92%) |
| Clean bins flagged | 7 of 18 (specificity 61.11%) | 4 of 18 (specificity 77.78%) |
| Sent to a reviewer (20 to 449 px) | n/a | 3 photos |

Sources: `test_ensemble_table_1b_summary_metrics.csv` (20 px row), `ml/results/rule_tuning.json` and
`backend/tests/test_core.py::test_tuned_rule_reproduces_locked_test_counts` (counts). The 450 px threshold was chosen on
out-of-fold predictions of the 383 development photos (sensitivity 95.29%, specificity 81.19% there) and the locked-test
numbers were measured once afterwards, on the 5-fold ensemble's masks, which are the saved replay masks.

### First experiment: SegFormer-B2

Before Mask2Former I trained SegFormer-B2 ([notebook](../ml/segformer-b2-baseline.ipynb), [code](../ml/train_segformer_b2_kaggle.py)).

| Model | Test used | mIoU | Non-organic IoU | Items found (IoU ≥ 0.5) |
|---|---|---|---|---|
| SegFormer-B2 (first experiment) | 5-fold CV, all 450 photos | 91.98% | 83.65% | 43.21% |
| Mask2Former Swin-L (chosen) | 5-fold CV, 383 development photos | 96.17% | 92.96% | 62.54% |
| Mask2Former Swin-L (chosen) | locked test, 67 photos | **96.41%** | **92.75%** | 57.85% |

The CV rows are pooled out-of-fold scores. They are the closest like-for-like pair but not a controlled comparison: SegFormer's folds covered all 450 photos with a simpler grouping (16 × 9 thumbnail similarity) and had no locked test, while Mask2Former used time + dHash groups on 383 photos and kept 67 photos locked away. SegFormer-B2 is much smaller (about 27M parameters vs 215M), but in cross-validation it found fewer individual non-organic items (43% vs 63%) and made about twice as many false-alarm pieces per photo (1.58 vs 0.83), so I moved to Mask2Former. SegFormer numbers are from the notebook's own output cells; Mask2Former CV numbers are in `ml/results/inputs/oof_table_1b_summary_metrics.csv`.

## Why high mIoU does not mean good small-object detection

mIoU averages intersection-over-union per class over all pixels. Background and organic waste cover almost all pixels, so
their IoU is high easily. Non-organic waste is a tiny share of each photo, and its IoU is dominated by the few large items.
A model can reach 92.75% non-organic IoU while missing most small items. The object-level numbers show it:

* Items found at IoU >= 0.5: 57.85% recall and 62.02% precision (fold_0, `test_individual_folds_summary.csv`).
* Small items (<= 500 px): 11 of 61 found (18.03%). Crowded photos (more than 6 items): 47 of 89 (52.81%). Source: the
  failure table in `docs/MODEL_CARD.md`.
* On the 383 development photos, out-of-fold object recall at IoU >= 0.5 was 62.54%, and there were 0.83 false-alarm pieces
  per image (`oof_table_1b_summary_metrics.csv`).

The pipeline separates five things, which fail differently:

| Stage | What it produces | How it can be wrong |
|---|---|---|
| Semantic segmentation | a class for every pixel | boundaries, small items missed |
| Piece extraction | connected non-organic regions of 20 px or more (8-connectivity) | touching items merge into one piece |
| Bounding box | the piece's extent | follows the merged piece |
| Pick point | the pixel deepest inside the piece (distance-transform maximum) | an estimate, not a verified robot coordinate |
| Image decision | clean / needs review / contaminated from the non-organic pixel count | depends on the threshold and the camera |

## Failure analysis

See `docs/images/failure_gallery.png` and the table in `docs/MODEL_CARD.md`. Main patterns on the locked test:

* Small items are mostly missed.
* Crowded photos lose about half the items.
* Of the false non-organic regions, 49 of 65 lie on organic waste.
* Domain shift: trained on one top-down bin camera. Large plastic containers, trays or bin walls in view can be read
  as non-organic waste. Photos should be taken from above showing only the waste. An automatic container guardrail was
  tried and dropped, because it also changed two real contaminated locked-test photos (locked-041, locked-049).

## Limitations

* One bin setup, 450 photos. No result here predicts accuracy at another site, camera or lighting.
* Not tested on conveyor-belt photos.
* Only 18 clean photos in the locked test, so specificity is a coarse number (each photo is 5.6 points).
* Pick points are estimates for a gripper, never checked against a real robot.
* The browser demo's 67 sample results are saved predictions, so they show accuracy on those photos, not live inference. Photos
  outside the set run the smaller fast-mode INT8 model.
* Training code is in [ml/](../ml/): the Mask2Former notebook (with outputs) and a plain-Python export, plus the SegFormer-B2 notebook and export. They ran on Kaggle (T4) with the dataset attached and are not part of the app or CI.
