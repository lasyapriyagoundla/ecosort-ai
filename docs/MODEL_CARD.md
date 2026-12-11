# Model card: EcoSort AI, Mask2Former Swin-L fold_0

## Model details

| | |
|---|---|
| Architecture | Mask2Former with Swin-L backbone, 215.45M parameters |
| Starting weights | `facebook/mask2former-swin-large-ade-semantic` (ADE20K) |
| Classes | 0 background, 1 organic (wet), 2 non-organic (dry) |
| Checkpoint | `mask2former_swinl_fold_0_best.pt`, FP16, fold 0, best epoch 23, 760 tensors |
| Served file | `checkpoints/fold_0/model.safetensors`, SHA-256 `d71dc81f105ad5f5…` (full hash in `metadata.json`) |
| Library | transformers 5.x parameter names (`encoder.swin.*`); install `transformers>=5,<6` |
| Version | `fold_0-v1` with contamination rule `rule-v2-oof-tuned` |

## Intended use

* Checking photos of open organic-waste bins for non-organic items, with a person confirming every flag.
* Measuring contamination per bin over time (dashboard).

Out of scope:

* Fining or penalising people on the model's output alone: specificity on clean bins is 77.78% (4 of 18 clean
  locked-test bins still flagged).
* Conveyor-belt sorting or robot picking without new data and testing: never tested on conveyor photos.
* Hazardous, medical or electronic waste: not in the training classes.

## Training data

TU Wien Smart Trash Can dataset: 450 bin photos with expert pixel masks, resized to 1152 × 648.

| Split | Photos | Groups | Use |
|---|---|---|---|
| Locked test | 67 | 26 | Used once, after all choices were made |
| Development | 383 | 142 | 5-fold grouped CV: 76 / 70 / 70 / 67 / 100 photos |

Groups join near-duplicates (dHash distance ≤ 10 bits) and photos taken ≤ 90 minutes apart (168 groups), so
no evaluation photo has a near-twin in training. Split file: `ml/results/inputs/split_manifest.csv`.

Training: AdamW, learning rate 1.5e-5 (backbone) and 1.5e-4 (head), 2 warm-up epochs then cosine, effective batch
8 (2 × 4 accumulation), FP16, up to 25 epochs for fold 0 with early-stopping patience 8. Best epoch chosen by
0.6 × mIoU + 0.4 × non-organic IoU on the fold's validation photos.

## Inference

RGB → resize to 1152 × 648 (`INTER_AREA`) → ImageNet normalisation → 512 × 512 sliding window, stride 320
(6 tiles) → semantic probabilities (class softmax without the null class × mask sigmoid) → tile average →
horizontal-flip average → argmax. Code: `backend/ecosort/inference/mask2former.py`.

| Mode | Time per photo (T4) | Locked-test mIoU |
|---|---|---|
| accurate (served) | 1,180 ms | 96.41% (non-organic IoU 92.75%) |
| standard (no flip) | 642 ms | 96.24% (92.38%) |
| fast (one 512 × 512 pass) | 126 ms | 94.84% (89.50%) |
| fast, INT8 ONNX (runs in the browser) | not timed on a T4 | 94.74% (89.25%) |
| 5-fold ensemble | 6,659.9 ms | 96.42% (92.69%) |

Timings for the first three rows: Kaggle T4, the 67 locked-test photos (developer's benchmark run; the raw file is not
in the repository). The ensemble time comes from `ml/results/inputs/inference_speed_vram_benchmark.csv`, which
also holds an earlier run of the single-model modes (1,332 / 659.5 / 117.1 ms).

Peak GPU memory: 4.05 GB.

## Evaluation

### Locked test (67 photos), fold_0 alone

| Metric | Value |
|---|---|
| mIoU (3 classes) | 96.41% |
| Non-organic IoU | 92.75% |
| Organic IoU | 97.42% |
| Pixel accuracy | 99.04% |
| Non-organic F1 | 96.24% |
| Image-level ROC-AUC | 97.34% |
| Object recall (IoU ≥ 0.5) | 57.85% |

Fold 0 validation (76 photos), post-training evaluation: mIoU 96.61%, non-organic IoU 94.70%. The checkpoint's
own training-time record is mIoU 96.56%, non-organic IoU 94.63%.

### 5-fold cross-validation (383 photos)

mIoU 96.12% mean (range 95.33–96.67), non-organic IoU 92.83% mean (range 91.29–94.70).

### Contamination rule

Image-level metrics leave out empty-bin photos, as in the notebook.

| | Development, 383 photos (old → new) | Locked test, 67 photos (old → new) |
|---|---|---|
| Sensitivity | 98.91% → 95.29% | 97.92% → 97.92% |
| Specificity | 73.27% → 81.19% | 61.11% → 77.78% |

Threshold chosen on development photos only (highest specificity with sensitivity ≥ 95%, steps of 10 px):
**450 px**. Photos with 20–449 px go to a reviewer instead of being cleared. Development predictions come from
the five fold models; locked-test numbers from the 5-fold ensemble's saved predictions. Re-check on fold_0's own
predictions with `ml/reproduce_locked_test.py`.

### Failure modes (locked test, 5-fold ensemble)

| Bucket | Items found (IoU ≥ 0.5) |
|---|---|
| Small non-organic items (≤ 500 px) | 11 of 61 (18.03%) |
| Photos with a single item | 8 of 9 (88.89%) |
| Crowded photos (> 6 items) | 47 of 89 (52.81%) |
| False non-organic regions lying on organic waste | 49 of 65 (75.38%) |

See `docs/images/failure_gallery.png`.

**Domain shift:** trained on one top-down bin camera. Large plastic containers, trays or bin walls in view can be read as non-organic waste. Take photos from above showing only the waste.

## Ethical and practical considerations

* A wrongly flagged bin can mean wasted work or blame for whoever filled it. The system never acts alone:
  flags go to a review queue, and the dashboard reports how many flags reviewers confirm.
* Photos may show people's hands or faces near bins. Mount cameras to frame only the bin opening and keep
  photos only as long as needed for review and retraining.
* The model saw one bin type, one camera and one site. Expect lower accuracy elsewhere until new photos are
  labelled and the model is fine-tuned; watch the drift metric (`ecosort_non_organic_p995`).

## How to reproduce

```bash
python ml/convert_checkpoint.py --ckpt mask2former_swinl_fold_0_best.pt --out checkpoints/fold_0
python ml/reproduce_locked_test.py --data /path/to/dataset       # expects 96.41% / 92.75% within 0.05
python ml/tune_contamination_rule.py                             # 450 px, 61.11% -> 77.78%
python ml/benchmark_modes.py --data /path/to/dataset             # accuracy and speed of the three modes
```
