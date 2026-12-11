# Running and deploying EcoSort AI

What you can reach without installing anything, and what needs setup:

| | What | Needs |
|---|---|---|
| A | **Browser demo**, public: https://ecosort-ai-lasyapriya.vercel.app/ | a browser |
| B | **Full stack**, Docker Compose (API, queue, worker, database, web app) in replay mode | Docker, run locally |
| C | **GPU inference** (real Mask2Former on new photos) | NVIDIA GPU, container toolkit, the converted checkpoint |
| D | Future: hosted API, object storage, migrations | not built |

Only A is deployed publicly. B and C are reproducible locally. No server, database or GPU is hosted for the public site.

## Prerequisites

Node.js 22, Python 3.10 or newer (CI uses 3.12), Docker with Compose v2 for B and C. Never commit `.env`; copy
`.env.example` and edit it.

## A. Web app, local development

```bash
cd frontend
npm install
npm run dev            # http://localhost:5173, browser-only mode
npm run typecheck && npm test && npm run build
npm run preview        # serves the production build
```

Browser-only mode analyses the 67 sample photos from saved results, and any other photo with the on-device model
after you press **Download model** (about 274 MB, stored once in Cache Storage). The dev and preview servers send
`Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp`, as `vercel.json` does.

The on-device model needs a normal browser window. Private (Incognito) windows cannot store a file that large, so the
model download fails there.

## Deploy to Vercel (browser-only site)

1. Push the repository to GitHub and import it in Vercel.
2. Set **Root Directory** to `frontend`. Vercel detects Vite (`npm run build`, output `dist`).
3. Environment variables (all optional):
   * `VITE_SITE_URL`: your site address, so link previews show the social image.
   * `VITE_REPO_URL`: adds a "Source code" link.
   * `VITE_MODEL_URL`: where the on-device model is downloaded from; defaults to the public Hugging Face file.
4. Deploy. `frontend/vercel.json` adds the cross-origin isolation headers. Without them (for example on GitHub Pages)
   the model runs single-threaded instead of failing.

## B. Full stack with Docker (replay mode, no GPU)

```bash
docker compose up --build
```

* Web app: http://localhost:8080, API docs: http://localhost:8080/api/docs, API: http://localhost:8000
* Services: PostgreSQL 16, Redis 7, FastAPI, one worker, nginx serving the built web app.
* `MODEL_BACKEND` defaults to `replay`: only the 67 locked-test photos are recognised.
* To reset: `docker compose down -v`. Set `API_KEY` to require an `X-API-Key` header on writes.
* Smoke test against a running stack: `python scripts/smoke_test.py --base http://localhost:8000`
* Optional Prometheus: `docker compose -f docker-compose.yml -f docker-compose.monitoring.yml up` (port 9090).

Without Docker, run the API alone (SQLite, no queue, jobs run in the request's background task):

```bash
pip install -r backend/requirements.txt
cd backend && DATABASE_URL=sqlite:///../data/ecosort.db STORAGE_DIR=../data/storage \
  REPLAY_DIR=../demo/samples MODEL_BACKEND=replay uvicorn ecosort.api.main:app --port 8000
```

Then build the frontend with `VITE_API_BASE=http://localhost:8000` (or run `npm run dev` with the dev proxy, which sends
`/api` to port 8000 when `VITE_API_BASE=/api`).

## C. GPU inference

Needs an NVIDIA GPU and the NVIDIA Container Toolkit.

```bash
# 1. Convert the notebook checkpoint to safetensors (numpy only, refuses code in the pickle)
python ml/convert_checkpoint.py --ckpt mask2former_swinl_fold_0_best.pt --out checkpoints/fold_0

# 2. Start the stack with the GPU worker (MODEL_BACKEND=mask2former, INFERENCE_MODE=accurate by default)
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build

# 3. Prove the served model reproduces the reported score (needs the dataset)
python ml/reproduce_locked_test.py --data /path/to/TUW_2024-SmartTrashCan_Organic_Waste_Dataset
ECOSORT_DATA_DIR=/path/to/dataset pytest -m gpu

# 4. Accuracy and speed of the three modes
python ml/benchmark_modes.py --data /path/to/dataset --checkpoint checkpoints/fold_0
```

`INFERENCE_MODE` is `accurate`, `standard` or `fast`. The checkpoint is not in git; `checkpoints/README.md` explains
how to place it, or set `HF_MODEL_REPO` (and `HF_TOKEN` if the repo is private) to download it at start.

## Tests and lint

```bash
pip install -r backend/requirements-dev.txt
ruff check backend ml scripts
pytest -q                                      # 42 tests; GPU tests are skipped by default
python ml/tune_contamination_rule.py           # re-derives the 450 px rule

cd frontend
npm run typecheck && npm test                  # 72 tests, including parity on 67 masks
npx playwright install chromium                # once
npm run e2e                                    # 17 browser tests incl. axe; E2E_CHANNEL=msedge uses installed Edge
```

CI (`.github/workflows/ci.yml`) runs ruff, pytest, the rule re-tuning, typecheck, vitest, the build, and a Docker
Compose smoke test. A manual workflow (`loadtest.yml`) runs Locust against the stack. Playwright is not part of CI.

## Load test

```bash
make loadtest      # needs a running stack; fails if p95 targets in loadtest/check_slo.py are missed
```
