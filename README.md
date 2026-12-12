<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="frontend/public/brand/ecosort-logo-dark.svg">
    <img src="frontend/public/brand/ecosort-logo.svg" alt="EcoSort AI" width="320">
  </picture>
</p>

<h1 align="center">EcoSort AI</h1>

<p align="center"><b>An end-to-end computer vision system that detects non-organic contamination in organic waste, segments individual items, estimates removal points, and routes uncertain predictions for human review.</b></p>

<p align="center">
  <a href="https://ecosort-ai-lasyapriya.vercel.app/"><b>Live demo</b></a> ·
  <a href="https://github.com/lasyapriyagoundla/ecosort-ai">GitHub</a> ·
  <a href="docs/demo/ecosort-demo.mp4">Demo video (45 s)</a> ·
  <a href="docs/MODEL_CARD.md">Model card</a>
</p>

<p align="center">
  <a href="https://github.com/lasyapriyagoundla/ecosort-ai/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/lasyapriyagoundla/ecosort-ai/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white">
  <img alt="React" src="https://img.shields.io/badge/React%2019-TypeScript-3178C6?logo=react&logoColor=white">
  <img alt="ONNX Runtime Web" src="https://img.shields.io/badge/ONNX%20Runtime-Web-005CED?logo=onnx&logoColor=white">
  <img alt="PostgreSQL" src="https://img.shields.io/badge/PostgreSQL-4169E1?logo=postgresql&logoColor=white">
  <img alt="Redis" src="https://img.shields.io/badge/Redis%20%2B%20RQ-DC382D?logo=redis&logoColor=white">
  <img alt="Docker" src="https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white">
  <img alt="License MIT" src="https://img.shields.io/badge/License-MIT-green">
</p>

<p align="center"><img src="docs/demo/ecosort-demo.gif" alt="EcoSort AI demo: check a photo, read the result, review, dashboard" width="860"></p>

| **96.41%** mIoU | **92.75%** non-organic IoU | **7 → 4 of 18** clean bins wrongly flagged |
|:---:|:---:|:---:|
| Mask2Former Swin-L, locked test of 67 photos | same test | after tuning the decision rule on development data only |

<details>
<summary><b>Table of contents</b></summary>

1. [What you can try right now](#what-you-can-try-right-now)
2. [Problem and solution](#problem-and-solution)
3. [Key features](#key-features)
4. [Screenshots](#screenshots)
5. [System architecture](#system-architecture)
6. [AI/ML methodology](#aiml-methodology) (dataset, model, training, results, failures)
7. [Contamination decision logic](#contamination-decision-logic)
8. [Human-in-the-loop workflow](#human-in-the-loop-workflow)
9. [Frontend, backend, API and database](#frontend-backend-api-and-database)
10. [Technology stack](#technology-stack)
11. [Engineering decisions](#engineering-decisions)
12. [Security and reliability](#security-and-reliability)
13. [Installation and deployment](#installation-and-deployment)
14. [Testing and CI/CD](#testing-and-cicd)
15. [Monitoring and MLOps](#monitoring-and-mlops)
16. [Limitations](#limitations)
17. [Roadmap](#roadmap)
18. [Repository structure](#repository-structure)
19. [Developer](#developer)
20. [References and acknowledgements](#references-and-acknowledgements)

</details>

---

## What you can try right now

| | What it is | Where |
|---|---|---|
| **Public** | Browser demo: React + TypeScript, no server. Pick any of the 67 sample photos, or download the on-device model to analyse your own. | https://ecosort-ai-lasyapriya.vercel.app/ |
| Local | Full stack in Docker (FastAPI, Redis, worker, PostgreSQL, nginx), replay mode, no GPU | `docker compose up --build` |
| Local, GPU | Real Mask2Former on new photos | [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md#c-gpu-inference) |

**Only the browser demo is deployed.** The API, queue, database and GPU worker are not hosted publicly; you run them from this repository.

In the browser demo:

* The 67 sample photos show **saved predictions** (the 5-fold ensemble's masks), instantly. The result page labels them `replay`.
* Any other photo is analysed on your device by an **INT8 ONNX model (273.6 MB, fast mode)** after you press **Download model**. It is stored once in the browser's Cache Storage. Tested manually in normal Chrome: about 29 s on the developer's laptop CPU. It fails in Incognito because private windows cannot store a file that large. Use a normal browser window.
* Photos never leave your device. Checks, reviews and the dashboard are stored in your browser (IndexedDB).

## Problem and solution

Composting and biogas plants reject organic waste that contains plastic, foil and packaging, and someone has to open the bin and look. EcoSort AI looks at a photo of the open bin and answers:

* **Clean**: no significant non-organic waste. Send to composting.
* **Contaminated**: "Remove the 3 marked non-organic items", each item boxed, numbered and given an estimated pick point.
* **Needs review**: a small possible item; a person confirms before anyone acts.

A semantic-segmentation model labels every pixel (background, organic, non-organic). Post-processing turns the non-organic pixels into individual pieces and a decision, and flagged photos go to a review queue.

## Key features

* Mask2Former Swin-L segmentation, fine-tuned on the TU Wien Smart Trash Can dataset.
* Per-item boxes, areas and estimated pick points; a three-way decision with a stated reason.
* Review queue with keyboard shortcuts, history with filters and CSV export, per-bin dashboard.
* Two execution modes from one codebase: in-browser (ONNX Runtime Web) and server (FastAPI, Redis/RQ, PostgreSQL).
* Python and TypeScript post-processing that agree on all 67 saved masks (187 items), tested.
* Light and dark themes, WCAG 2.2 AA axe scans of every page.

## Screenshots

Taken from the live site (https://ecosort-ai-lasyapriya.vercel.app/) and from the local build with demo data.

| Home: a real model result on a photo the model never saw | Result: every item boxed, with the reason |
|---|---|
| ![Home](docs/screenshots/live-home-desktop.png) | ![Result](docs/screenshots/live-result-desktop.png) |

| Review queue (demo data) | Dashboard (dark, demo data) |
|---|---|
| ![Review](docs/screenshots/final-review-1440-dark.png) | ![Dashboard](docs/screenshots/final-dashboard-1440-dark.png) |

| Dark theme | Phone (390 px) |
|---|---|
| ![Dark](docs/screenshots/live-home-desktop-dark.png) | <img src="docs/screenshots/live-home-mobile.png" alt="Phone view" width="240"> |

All pages in both themes, desktop and phone: [docs/screenshots/](docs/screenshots/).

## System architecture

```mermaid
flowchart LR
  subgraph Browser["Browser demo (Vercel, public)"]
    UI[React + TypeScript] --> TS[pipeline.ts] --> IDB[(IndexedDB)]
    UI --> WK[Web Worker<br/>ONNX Runtime Web]
  end
  subgraph Stack["Full stack (docker compose, local)"]
    API[FastAPI] --> PG[(PostgreSQL)]
    API -->|enqueue| RQ[(Redis / RQ)] --> W[Worker<br/>Mask2Former or replay]
    W --> PG
  end
  CAM[Camera or phone] --> API
  WEB[Same React app] --> API
```

Browser-only workflow, full-stack sequence, review lifecycle, training workflow and API request lifecycle:
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## AI/ML methodology

**Dataset.** TU Wien Smart Trash Can organic-waste dataset: 450 top-down bin photos with pixel masks, resized to 1152 × 648. Locked test: 67 photos, used once. Development: 383 photos in 5 folds. Splits are **grouped**: photos with near-identical content (dHash distance ≤ 10) or taken within 90 minutes share a group, so no evaluation photo has a near-twin in training.

**Model.** Mask2Former with a Swin-L backbone (215.5M parameters), starting from `facebook/mask2former-swin-large-ade-semantic`. Three classes: background, organic, non-organic. Inference: 512 × 512 sliding window (stride 320) with horizontal-flip averaging. The service runs one fold (fold_0), because the 5-model ensemble is 5 times slower for no locked-test gain.

**First experiment: SegFormer-B2.** Before Mask2Former I trained SegFormer-B2 ([notebook](ml/segformer-b2-baseline.ipynb), [code](ml/train_segformer_b2_kaggle.py)).

| Model | Test used | mIoU | Non-organic IoU | Items found (IoU ≥ 0.5) |
|---|---|---|---|---|
| SegFormer-B2 (first experiment) | 5-fold CV, all 450 photos | 91.98% | 83.65% | 43.21% |
| Mask2Former Swin-L (chosen) | 5-fold CV, 383 development photos | 96.17% | 92.96% | 62.54% |
| Mask2Former Swin-L (chosen) | locked test, 67 photos | **96.41%** | **92.75%** | 57.85% |

The CV rows are pooled out-of-fold scores. They are the closest like-for-like pair but not a controlled comparison: SegFormer's folds covered all 450 photos with a simpler grouping (16 × 9 thumbnail similarity) and had no locked test, while Mask2Former used time + dHash groups on 383 photos and kept 67 photos locked away. SegFormer-B2 is much smaller (about 27M parameters vs 215M), but in cross-validation it found fewer individual non-organic items (43% vs 63%) and made about twice as many false-alarm pieces per photo (1.58 vs 0.83), so I moved to Mask2Former.

**Training.** AdamW, learning rate 1.5e-5 (backbone) and 1.5e-4 (head), weight decay 0.05, 2 warm-up epochs then cosine decay (floor 5%), FP16, effective batch 8 (2 × gradient accumulation 4). Fold 0 trained for up to 25 epochs (early-stopping patience 8); folds 1–4 for up to 16 epochs (patience 5), shortened to fit Kaggle time limits. The best epoch is chosen on each fold's validation photos. Augmentation: random scale, 512 × 512 random crops (for a contaminated photo the crop is redrawn up to 3 times until it contains at least 20 non-organic pixels), horizontal and vertical flips, 90° rotations, small affine rotation/shear, colour jitter. Full training code: [ml/train_mask2former_swinl_kaggle.py](ml/train_mask2former_swinl_kaggle.py) (notebook with outputs: [ml/mask2former-swin-l-segmentation.ipynb](ml/mask2former-swin-l-segmentation.ipynb), Kaggle T4); result files: [ml/results/inputs/](ml/results/inputs/).

**Results** (each number is in a file under `ml/results/`; see [docs/EVALUATION.md](docs/EVALUATION.md)):

| Model | Evaluation | mIoU | Non-organic IoU |
|---|---|---|---|
| Mask2Former Swin-L | 5-fold grouped CV mean, 383 photos | 96.12% (95.33–96.67) | 92.83% |
| **fold_0 (served)** | **locked test, 67 photos** | **96.41%** | **92.75%** |
| 5-fold ensemble | locked test | 96.42% | 92.69% |

| fold_0 mode | mIoU | Non-organic IoU | Time per photo (Kaggle T4) |
|---|---|---|---|
| accurate (sliding window + flip) | 96.41% | 92.75% | 1.18 s |
| standard (sliding window) | 96.24% | 92.38% | 0.642 s |
| fast (one 512 × 512 pass) | 94.84% | 89.50% | 0.126 s |
| fast, INT8 ONNX (the browser model) | 94.74% | 89.25% | not timed on a T4 |

On the 67 locked photos the INT8 browser model caught 45 of 48 dirty bins and wrongly flagged 4 of 18 clean ones. Speed rows come from the developer's Kaggle benchmark run; the raw file is not in the repo.

**A high mIoU does not mean good small-object detection.** mIoU is dominated by the large background and organic regions. Counting items found at IoU ≥ 0.5, fold_0 finds only 57.85% of items on the locked test, **18.03%** of small items (≤ 500 px) and **52.81%** in crowded photos. That is why borderline and flagged photos go to a person.

**Failure analysis.** Small items are missed, crowded photos lose about half their items, and large plastic containers, trays or bin walls can be read as non-organic (domain shift: one top-down camera). See [docs/images/failure_gallery.png](docs/images/failure_gallery.png) and [docs/EVALUATION.md](docs/EVALUATION.md).

![Failure gallery](docs/images/failure_gallery.png)

Pieces, boxes and pick points are different steps: segmentation labels pixels; piece extraction groups connected non-organic pixels (≥ 20 px); the box is the piece's extent; the pick point is the pixel deepest inside the piece (an estimate, not a verified robot coordinate); the decision is made on the image's total non-organic pixel count.

## Contamination decision logic

| Non-organic pixels (on 1152 × 648) | Decision |
|---|---|
| fewer than 20 | **Clean** |
| 20 to 449 | **Needs review** |
| 450 or more | **Contaminated** |

The notebook flagged any photo with 20 or more pixels, which wrongly flagged **7 of 18** clean locked-test bins. I chose 450 px using only out-of-fold predictions on the 383 development photos (highest specificity with sensitivity ≥ 95%), then measured it once on the locked test:

| Locked test (67 photos) | 20 px rule | 450 px rule |
|---|---|---|
| Contaminated bins flagged | 47 of 48 (97.92%) | 47 of 48 (97.92%) |
| Clean bins wrongly flagged | 7 of 18 (specificity 61.11%) | **4 of 18 (77.78%)** |
| Sent to a reviewer | n/a | 3 photos |

18 clean photos is a small sample: each one moves specificity by 5.6 points. Reproduce with `python ml/tune_contamination_rule.py` (CI runs it).

![Threshold trade-off](docs/images/rule_tuning.png)

## Human-in-the-loop workflow

Every flagged photo lands in a review queue. A reviewer marks it `confirmed`, `false_alarm` or `missed`. Verdicts are stored per check; the dashboard shows the reviewer confirm rate and contamination per bin. Using verdicts as new training data is on the roadmap, not built. Lifecycle diagram: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#d-human-in-the-loop-review).

## Frontend, backend, API and database

**Frontend** (`frontend/`): React 19, TypeScript, Vite, Tailwind CSS v4, Radix UI. One `Backend` interface with two implementations: `LocalBackend` (IndexedDB + replay + on-device ONNX) and `ApiBackend` (FastAPI). Inference runs in a Web Worker so the page never freezes.

**Backend** (`backend/ecosort/`): `core/` (preprocess, post-process, rule, pipeline), `inference/` (mask2former, replay, stub), `api/` (FastAPI), `db/` (SQLAlchemy), `jobs.py` + `worker.py` (RQ), `observability.py` (Prometheus).

**API** (interactive docs at `/api/docs` when running the stack):

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/v1/checks` | Upload a photo (`file`, optional `bin_id`, `source`). Returns `202` and an id. |
| `GET` | `/v1/checks/{id}` | Status and result: decision, advice, shares, items with boxes and pick points |
| `GET` | `/v1/checks/{id}/{asset}` | `overlay.png`, `photo.jpg` or `mask.png` |
| `GET` | `/v1/checks` | History with filters and paging |
| `GET` | `/v1/review-queue` | Flagged checks without a verdict |
| `POST` | `/v1/checks/{id}/review` | `{"verdict": "confirmed" \| "false_alarm" \| "missed"}` |
| `GET`/`POST`/`PATCH`/`DELETE` | `/v1/bins` | List, add, rename, delete your own bins (built-in bins are read-only) |
| `GET` | `/v1/stats`, `/v1/model` | Dashboard numbers; served model, rule and scores |
| `GET` | `/healthz`, `/readyz`, `/metrics` | Liveness, readiness (database and Redis), Prometheus |

```bash
curl -F file=@bin.jpg -F bin_id=cafeteria http://localhost:8000/v1/checks
```

**Database** (PostgreSQL in Docker, SQLite for tests and local runs; SQLAlchemy 2): `bins` (17 built-in bin types plus your own), `checks` (status, decision, counts, timings, full result JSON) and `reviews` (one verdict per check). Tables are created with `create_all`; there are no migrations yet.

## Technology stack

| Area | Tools |
|---|---|
| ML | Mask2Former Swin-L (Hugging Face transformers 5.x, PyTorch), safetensors, ONNX / ONNX Runtime Web (INT8) |
| Frontend | React 19, TypeScript, Vite, Tailwind v4, Radix UI, Recharts, cmdk, IndexedDB, Web Workers |
| Backend | Python, FastAPI, SQLAlchemy, PostgreSQL, Redis, RQ, Pydantic, Prometheus client |
| Delivery | Docker, Docker Compose, GitHub Actions, Vercel, Locust |
| Quality | pytest, ruff, Vitest, Playwright, axe-core |

## Engineering decisions

Thirteen decisions, each with the problem, the choice, the implementation, the benefit and the remaining limit: [docs/ENGINEERING_DECISIONS.md](docs/ENGINEERING_DECISIONS.md). In short:

* **Compared SegFormer-B2 and Mask2Former Swin-L**; chose Mask2Former because it found more items and made fewer false alarms in cross-validation, accepting a bigger, slower model.
* **Browser and server from one app**, so a free public demo exists without a GPU bill.
* **Queue instead of a blocking request**; the worker keeps the model loaded between photos.
* **Pickle-free weights**: the 421 MB `.pt` is converted to safetensors by a reader that refuses code.
* **Replay mode** so anyone can run the whole stack on a laptop; CI uses it.
* **Same post-processing in Python and TypeScript**, locked together by a 67-mask parity test.
* **Grouped CV and a locked test**, and a decision threshold tuned on development data only.

## Security and reliability

* Uploads: 15 MB limit (`MAX_UPLOAD_MB`), JPEG/PNG/WebP decoded and validated before queuing, minimum size, decompression-bomb guard.
* Optional `API_KEY`: when set, every write endpoint requires an `X-API-Key` header (constant-time compare). There are no user accounts.
* Containers run as a non-root user; no secrets in the repository (`.env.example` only).
* Weights are loaded from safetensors; the server never unpickles anything.
* Readiness checks the database and Redis; request ids and JSON logs on every request.
* Browser: the model download is explicit, can be retried, is checked for completeness before it is cached, and failures (network, storage, memory) show a message instead of crashing the page.

## Installation and deployment

Full commands for every path are in **[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)**. The short version:

```bash
# Browser demo, local
cd frontend && npm install && npm run dev

# Full stack, replay mode (no GPU): http://localhost:8080
docker compose up --build

# Real model on an NVIDIA GPU
python ml/convert_checkpoint.py --ckpt mask2former_swinl_fold_0_best.pt --out checkpoints/fold_0
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

**Vercel**: import the repository, set Root Directory to `frontend`. Optional variables: `VITE_SITE_URL` (so link previews show the social image: set it to your site address), `VITE_MODEL_URL`, `VITE_REPO_URL`. `frontend/vercel.json` sends the cross-origin isolation headers that let the model use several WebAssembly threads; without them it runs single-threaded.

## Testing and CI/CD

| Layer | What |
|---|---|
| `pytest` (42 tests) | rule boundaries, pieces and pick points, EXIF rotation, bad uploads, sliding-window layout, metrics, the locked-test rule counts, the checkpoint converter, the API end to end (upload → result → review → stats, API key, size limit) |
| `vitest` (72 tests) | the browser's post-processing equals the Python server on all 67 saved masks |
| Playwright (17 tests) | check a photo, keyboard review, history and CSV, cameras, bins, themes, 404, plus axe WCAG 2.2 AA scans of every page in both themes at desktop and phone width |
| GPU reproduction | `pytest -m gpu` and `ml/reproduce_locked_test.py` must reproduce 96.41% ± 0.05 (needs the dataset and a GPU) |
| CI (GitHub Actions) | ruff, pytest, rule re-tuning, typecheck, vitest, build, then `docker compose up` and a smoke test through API, queue and worker. Playwright and the GPU test are not in CI. |
| Load test | Locust scenario with pass/fail latency targets (manual workflow) |

## Monitoring and MLOps

Prometheus metrics: request latency, inference time per mode, decisions per bin, reviewer verdicts, queue depth and the image-level non-organic score distribution as a drift signal (`docker-compose.monitoring.yml`). There is no hosted dashboard, model registry or automated retraining; `backend/ecosort/model_registry.json` is a plain file with the served model and its scores.

## Limitations

> Personal project by Goundla Lasya Priya. All results come from one dataset and one bin setup and are not a guarantee for other sites or conveyor belts.

* One bin setup and 450 photos; accuracy elsewhere is unknown.
* Not tested on conveyor-belt photos.
* Small items are often missed, and crowded photos lose about half their items.
* 18 clean photos in the locked test make specificity a coarse number.
* Pick points are estimates, not verified robot-control coordinates.
* The public demo shows saved predictions for the 67 samples; other photos use the smaller fast-mode INT8 model. A WebAssembly run takes seconds per photo, and the 274 MB download needs a normal (non-private) browser window.
* Non-16:9 photos are stretched to the training shape (the result says so).
* No user accounts, migrations or shared storage; the full stack is a single-machine reference setup.

## Roadmap

1. Measure the INT8 model's speed on the target devices; consider a smaller export.
2. Re-check the 450 px threshold on fold_0's own predictions and on new site photos.
3. Separate touching items so each gets its own pick point.
4. Retrain from reviewer verdicts.
5. Accounts for reviewers, Alembic migrations, object storage.
6. A small pilot on real bins, reporting how many flags reviewers confirm.

## Repository structure

```
backend/ecosort/   core, inference (mask2former, replay, stub), api, db, jobs + worker, observability
backend/tests/     unit, API, converter and GPU reproduction tests
frontend/          React + TypeScript app (browser build for Vercel, API build for Docker); e2e/ holds Playwright tests
ml/                checkpoint converter, rule tuning, locked-test reproduction, mode benchmark, result CSVs
ml/mask2former-swin-l-segmentation.ipynb   Kaggle training code, Mask2Former Swin-L (with outputs)
ml/train_mask2former_swinl_kaggle.py       the same code as plain Python, readable on GitHub
ml/segformer-b2-baseline.ipynb             first experiment, SegFormer-B2 (with outputs)
ml/train_segformer_b2_kaggle.py            the same code as plain Python
demo/samples/      67 locked-test photos with the model's saved predictions
docs/              ARCHITECTURE, ENGINEERING_DECISIONS, EVALUATION, DEPLOYMENT, MODEL_CARD, screenshots, demo video
loadtest/          Locust scenario and pass/fail targets
scripts/           smoke test, demo recorder
```

## Developer

**Goundla Lasya Priya**, B.Tech Computer Science and Engineering (AI & Cloud Computing), KL University, 2024–2028.
EcoSort AI is my independent personal project.

GitHub: [lasyapriyagoundla](https://github.com/lasyapriyagoundla) · LinkedIn: [Goundla Lasya Priya](https://www.linkedin.com/in/goundla-lasya-priya-55972531a/)

## References and acknowledgements

* Dataset: TU Wien Smart Trash Can organic-waste dataset (Wolling et al., 2024). Check the dataset's licence before redistributing the photos in `demo/samples/`.
* Base model: [`facebook/mask2former-swin-large-ade-semantic`](https://huggingface.co/facebook/mask2former-swin-large-ade-semantic); Cheng et al., "Masked-attention Mask Transformer for Universal Image Segmentation", CVPR 2022.
* Liu et al., "Swin Transformer", ICCV 2021.
* On-device model: [`lasya29/ecosort-mask2former-fold0-onnx`](https://huggingface.co/lasya29/ecosort-mask2former-fold0-onnx) on Hugging Face.

Licensed under the [MIT License](LICENSE).
