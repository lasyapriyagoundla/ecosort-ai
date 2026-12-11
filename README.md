<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="frontend/public/brand/ecosort-logo-dark.svg">
    <img src="frontend/public/brand/ecosort-logo.svg" alt="EcoSort AI" width="320">
  </picture>
</p>

# EcoSort AI

**Finds non-organic (dry) waste in photos of organic (wet) waste bins, marks every item, and sends doubtful cases to a person.**

Mask2Former Swin-L fine-tuned on the TU Wien Smart Trash Can dataset, in two forms:

* **Live demo (no server):** a React + TypeScript site on Vercel. Everything runs in the visitor's browser,
  so it costs nothing to host and the photo never leaves the device. **Live link:** `https://<your-site>.vercel.app`
* **Full stack (Docker):** camera or phone → FastAPI → Redis queue → model worker → PostgreSQL → the same web app,
  with a shared review queue and dashboard.

![EcoSort AI demo](docs/demo/ecosort-demo.gif)

[Full demo video (45 s, MP4)](docs/demo/ecosort-demo.mp4), recorded from the browser-only build.

> Tested on bin photos only. Not yet tested on conveyor photos.

## Screenshots

| Home: a real model result on a photo the model never saw | The result: every item boxed, with the reason for the decision |
|---|---|
| ![Home](docs/screenshots/final-home-1440-light.png) | ![Result](docs/screenshots/final-result-1440-light.png) |

| Review queue: one photo at a time, with keyboard shortcuts | Dashboard (dark theme, demo data) |
|---|---|
| ![Review](docs/screenshots/final-review-1440-dark.png) | ![Dashboard](docs/screenshots/final-dashboard-1440-dark.png) |

The interface has a warm light theme and a warm dark theme (Light / Dark / System). Every page, in both themes at
1440 px and 390 px, is in [docs/screenshots/](docs/screenshots/) (`final-*`).

---

## The problem

Composting plants and biogas units reject organic waste that contains plastic, foil and packaging. Today someone
has to open each bin and look. EcoSort AI looks for them: a fixed camera (or a phone) photographs the open bin and
the system answers in about 1.3 seconds on a T4 GPU:

* **Clean**: no non-organic waste, send to composting.
* **Contaminated**: "Remove the 3 marked non-organic items", with each item boxed, numbered, measured and given a
  pick point for a gripper.
* **Needs review**: a small possible item; a person confirms before anyone acts.

Every flagged photo goes to a review queue. Reviewer verdicts are stored and become new training data.

## Results

All numbers come from the training notebook's evaluation files (`ml/results/inputs/`).

| Model | Evaluation | mIoU (3 classes) | Non-organic IoU |
|---|---|---|---|
| TU Wien paper (Wolling et al., 2024), Mask2Former Swin-L | single fixed split, 45 test photos | 96.43% | not reported |
| SegFormer-B2 baseline (mine) | 5-fold grouped CV, mean (range) | 91.97% (89.69–94.43) | 83.81% |
| **Mask2Former Swin-L (mine)** | 5-fold grouped CV, 383 photos, mean (range) | **96.12%** (95.33–96.67) | **92.83%** |
| **Mask2Former Swin-L, fold_0 (served)** | **locked test, 67 photos never used in training** | **96.41%** | **92.75%** |
| Mask2Former Swin-L, 5-fold ensemble | locked test, 67 photos | 96.42% | 92.69% |

* The SegFormer baseline used a different split, so the +9.0-point non-organic gain is indicative, not exact.
* Splits are grouped (near-duplicate photos and photos taken within 90 minutes share a group), so no photo
  in a validation or test fold has a near-twin in training.
* The service runs fold_0 alone: the 5-model ensemble is 5 times slower for no locked-test gain.

### Fewer false alarms: a measured improvement

The notebook flagged a photo when 20 or more pixels looked non-organic. On the locked test that wrongly flagged
**7 of 18 clean bins**. I chose a new threshold using only the 383 development photos (highest specificity while
sensitivity stays at or above 95%), then measured it once on the locked test:

| Locked test (67 photos) | Old rule (20 px) | New rule (450 px) |
|---|---|---|
| Contaminated bins flagged (sensitivity) | 47 of 48 (97.92%) | 47 of 48 (97.92%) |
| Clean bins wrongly flagged | 7 of 18 | **4 of 18** |
| Specificity | 61.11% | **77.78%** |
| Photos sent to a reviewer (20–449 px) | – | 3 |

![Threshold trade-off on development photos](docs/images/rule_tuning.png)

Reproduce: `python ml/tune_contamination_rule.py` (CI runs it on every push). Caveat: 18 clean photos is a small
sample, so each one moves specificity by 5.6 points.

### Failure gallery

![Failure gallery](docs/images/failure_gallery.png)

Known weaknesses on the locked test: small items (≤ 500 px) are found only **18.03%** of the time, and in crowded
photos **52.81%** of items are found. This is why flagged and borderline photos go to a person. Details in the
[model card](docs/MODEL_CARD.md).

## Architecture

![Architecture](docs/images/architecture.png)

```mermaid
flowchart LR
  CAM[Bin camera / phone] -->|POST /v1/checks| API[FastAPI]
  WEB[Web app] --> NGINX[nginx] --> API
  API --> FILES[(File storage)]
  API --> PG[(PostgreSQL)]
  API -->|enqueue| REDIS[(Redis)] --> WORKER[GPU worker<br/>Mask2Former fold_0]
  WORKER --> POST[Pieces, pick points,<br/>3-way rule] --> PG
  PG --> REVIEW[Review verdicts -> retraining set]
```

Design choices:

* **Queue, not a blocking request.** The model takes 1.3 s; cameras should not wait. Uploads return `202` at once
  and the GPU worker takes jobs from Redis. Add workers to scale.
* **One model load per worker.** RQ's `SimpleWorker` keeps the 215M-parameter model in GPU memory between photos.
* **Same preprocessing as training.** Resize to 1152 × 648 with `INTER_AREA`, 512 × 512 sliding window with
  stride 320, horizontal-flip averaging: a line-by-line port of the notebook, checked by a reproduction test.
* **Safe weights.** The 421 MB `.pt` is converted to `safetensors` by a reader that refuses any code in the pickle.
  The server never unpickles anything.
* **Demo mode.** `MODEL_BACKEND=replay` serves the model's saved predictions for the 67 locked-test photos, so
  anyone can run the whole stack on a laptop without a GPU.
* **One web app, two backends.** The React app talks to the FastAPI server when built with `VITE_API_BASE=/api`
  (Docker), and runs everything in the browser otherwise (Vercel): post-processing, the contamination rule,
  storage (IndexedDB), review queue and dashboard. The TypeScript post-processing is tested against the Python
  server on all 67 masks and gives identical results (187 items, same boxes and pick points).

## Quick start

### Live site on Vercel (free, no card)

1. Push this repository to GitHub.
2. On vercel.com, sign in with GitHub, choose **Add New → Project**, and import the repository.
3. Set **Root Directory** to `frontend`. Vercel detects Vite; keep the defaults.
4. Optional: add the environment variable `VITE_REPO_URL` = your GitHub link, to show a "Source code" link.
5. Optional: add `VITE_MODEL_URL` to change where the on-device model is downloaded from. It defaults to the public
   Hugging Face file `https://huggingface.co/lasya29/ecosort-mask2former-fold0-onnx/resolve/main/ecosort_fold0_int8.onnx`
   (INT8 ONNX, 273.6 MB). The host must allow cross-origin requests (Hugging Face does).
6. Click **Deploy**. Every push to `main` redeploys automatically.

`frontend/vercel.json` sends `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp`, which lets
the on-device model use several WebAssembly threads. On a host that cannot set these headers (for example GitHub Pages) it runs
single-threaded instead of failing.

Run it locally with `cd frontend && npm install && npm run dev`.

### Full stack, demo mode (any laptop, no GPU)

```bash
docker compose up --build
```

Open http://localhost:8080 (web app) and http://localhost:8080/api/docs (interactive API docs).

After changing the default bins, delete data/ecosort.db (local) or run docker compose down -v (Docker).

### Real model (NVIDIA GPU)

```bash
# 1. Convert the notebook checkpoint (numpy only, about 1 second)
python ml/convert_checkpoint.py --ckpt mask2former_swinl_fold_0_best.pt --out checkpoints/fold_0

# 2. Start the stack with the GPU worker
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build

# 3. Prove the served model gives the reported score (needs the dataset)
python ml/reproduce_locked_test.py --data /path/to/TUW_2024-SmartTrashCan_Organic_Waste_Dataset
```

The weights use transformers 5.x parameter names, so the GPU image installs `transformers>=5,<6`.
To deploy without copying files, upload `checkpoints/fold_0` to a Hugging Face model repo and set `HF_MODEL_REPO`.

## API

| Method | Path | What it does |
|---|---|---|
| `POST` | `/v1/checks` | Upload a photo (`file`, optional `bin_id`, `source=upload\|camera`). Returns `202` and an id. |
| `GET` | `/v1/checks/{id}` | Status and result: decision, advice, shares, items with boxes and pick points. |
| `GET` | `/v1/checks/{id}/overlay.png` | Photo with organic in green, non-organic in blue, items boxed. Also `photo.jpg`, `mask.png`. |
| `GET` | `/v1/checks` | History with filters (`bin_id`, `decision`, `status`) and paging. |
| `GET` | `/v1/review-queue` | Flagged checks without a verdict. |
| `POST` | `/v1/checks/{id}/review` | `{"verdict": "confirmed" \| "false_alarm" \| "missed"}` |
| `GET` | `/v1/stats` | Totals, per-bin contamination rate, reviewer confirm rate, median latency. |
| `GET` | `/v1/model` | Served model, rule and reported scores. |
| `GET` | `/healthz`, `/readyz`, `/metrics` | Liveness, readiness (database and Redis), Prometheus metrics. |

```bash
curl -F file=@bin.jpg -F bin_id=cafeteria http://localhost:8000/v1/checks
```

Part of a real result (locked-test photo 006, demo mode):

```json
{
  "decision": "contaminated",
  "advice": "Remove the 3 marked non-organic items before this bin goes to composting.",
  "shares_pct": {"background": 77.315, "organic": 22.3, "non_organic": 0.385},
  "non_organic_px": 2876,
  "pieces": [
    {"id": 1, "area_px": 2168, "share_of_photo_pct": 0.29, "bbox": [391, 464, 76, 52], "pick_point": [442, 485]},
    {"id": 2, "area_px": 656, "share_of_photo_pct": 0.088, "bbox": [340, 434, 23, 39], "pick_point": [350, 445]},
    {"id": 3, "area_px": 52, "share_of_photo_pct": 0.007, "bbox": [414, 434, 7, 11], "pick_point": [417, 441]}
  ],
  "rule": {"version": "rule-v2-oof-tuned", "clean_below_px": 20, "flag_at_px": 450}
}
```

Set `API_KEY` to require an `X-API-Key` header on every write.

## Engineering

| Area | What is in the repo |
|---|---|
| Web tests | `vitest`: the browser's post-processing must match the Python server exactly on all 67 saved masks; `tsc` type check; production build. |
| End-to-end and accessibility | `npm run e2e` (Playwright): check a photo, review with the keyboard, history filters and CSV export, cameras, bins, themes, plus an axe scan (WCAG 2.2 AA) of every page in both themes at desktop and phone width. It fails on any serious or critical issue. |
| Tests | `pytest`: rule boundaries, piece finding, pick points, EXIF rotation, bad uploads, the notebook's sliding-window layout, metrics, the locked-test rule counts, the converter (exact copy, refuses code in a pickle), and the API end to end (upload → result → review → stats, API key, size limit). |
| Reproduction | `ml/reproduce_locked_test.py` and `pytest -m gpu`: the served model must score 96.41% ± 0.05 on the locked test. |
| CI | GitHub Actions on every push: ruff, pytest, rule re-tuning, then `docker compose up` and a smoke test that sends photos through API, queue and worker and checks the result matches the saved model output. |
| Load test | Locust (`loadtest/`): cameras uploading every 5–15 s plus people browsing. Manual workflow with pass/fail targets: p95 < 500 ms for API calls, p95 < 5 s photo-to-result, < 1% errors. |
| Monitoring | Prometheus metrics: request latency, inference time per mode, decisions per bin, reviewer verdicts, and the image-level score distribution as a drift signal (`docker-compose.monitoring.yml`). |
| Security | Non-root containers, upload size and type checks, decompression-bomb guard, optional API key, pickle-free weights. |

```bash
pip install -r backend/requirements-dev.txt
pytest                                   # unit + API tests
locust -f loadtest/locustfile.py --host http://localhost:8000
python scripts/record_demo.py --base http://localhost:5173 --channel msedge   # re-record the demo (mp4 and gif need no system ffmpeg)
```

Web app checks, from `frontend/`:

```bash
npm run typecheck && npm test && npm run build
npx playwright install chromium          # once
npm run e2e                              # or: E2E_CHANNEL=msedge npm run e2e to use an installed Edge or Chrome
```

Social cards need an absolute image URL: build with `VITE_SITE_URL=https://<your-site>/ npm run build`.
For the live site, set the Vercel environment variable VITE_SITE_URL to your site address so link previews show the social image.

## Limitations

* Trained and tested on 450 photos from one bin setup (TU Wien). New bins, cameras or lighting need new photos and
  fine-tuning; the review queue collects them.
* Not yet tested on conveyor-belt photos.
* Small and crowded items are often missed (see the gallery).
* Non-16:9 photos are stretched to the training shape; the result says so.
* Speed and accuracy of the faster modes (`standard`, `fast`) are not measured yet: run `ml/benchmark_modes.py`.

## Roadmap

0. In progress: run the model in the browser (ONNX Runtime Web) after `ml/kaggle/ecosort_onnx_feasibility.ipynb`
   confirms the exported model reproduces the locked-test score; a CLIP check that refuses non-bin photos;
   MLflow model registry; Grafana; logins for reviewers; Alembic migrations.
1. Measure `standard` and `fast` modes and FP16/ONNX on the locked test (`ml/benchmark_modes.py`).
2. Re-check the 450 px rule on fold_0's own predictions (`ml/reproduce_locked_test.py` writes them).
3. Rerun SegFormer-B2 on the same split file for an exact comparison.
4. Separate touching items so each gets its own pick point for the robot arm.
5. A 2–4 week pilot on campus bins, reporting how many flags reviewers confirm.
6. Alembic migrations and S3/MinIO storage for multi-machine deployments.

## Repository layout

```
backend/ecosort/   core (preprocess, post-process, rule, pipeline), inference (mask2former, replay, stub),
                   api (FastAPI), db (SQLAlchemy), jobs + worker (RQ), observability
backend/tests/     unit, API, converter and GPU reproduction tests
frontend/          React + TypeScript web app (Vite): Vercel build runs in the browser, Docker build uses the API
ml/                checkpoint converter, rule tuning, locked-test reproduction, speed benchmark, result CSVs
demo/samples/      67 locked-test photos with the model's saved predictions (demo mode)
loadtest/          Locust scenario and pass/fail targets
docs/              model card, architecture, failure gallery, demo video
```

## Credits

Dataset: TU Wien Smart Trash Can organic waste dataset (Wolling et al., 2024). Check the dataset's licence before
publishing the photos in `demo/samples/`. Base model: `facebook/mask2former-swin-large-ade-semantic`.

Built by Goundla Lasya Priya, B.Tech CSE, for the Punarbhoomi waste-segregation project.
