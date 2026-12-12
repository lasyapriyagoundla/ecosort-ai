# Engineering decisions behind EcoSort AI

Thirteen decisions, each with the problem, the choice, how it is implemented, the benefit and what is still
limited. Every item points at code you can open.

## 1. Browser inference versus server inference

* **Problem.** A GPU server costs money and a public demo with no budget cannot keep one running. Photos of bins can
  also show people, so not uploading them is a plus.
* **Choice.** Ship a browser-only build next to the server build. Same React app, selected at build time:
  `VITE_API_BASE=/api` talks to FastAPI, otherwise `LocalBackend` runs in the browser.
* **Implementation.** `frontend/src/lib/backend.ts` picks `ApiBackend` or `LocalBackend` (both implement one `Backend`
  interface in `types.ts`). The browser backend keeps checks in IndexedDB.
* **Benefit.** Free hosting, nothing leaves the device, and the full UI (review, history, dashboard) works.
* **Limitation.** Browser inference uses a smaller, faster model (fast mode, INT8) and takes seconds on a laptop CPU.
  Data lives in one browser, so there is no shared review queue.

## 2. ONNX model deployment

* **Problem.** The 421 MB PyTorch checkpoint cannot run in a browser.
* **Choice.** An INT8 ONNX export (273.6 MB) hosted on Hugging Face, run by ONNX Runtime Web.
* **Implementation.** `onDevice.ts` downloads with progress and stores the file in Cache Storage after the user opts
  in. `onDevice.worker.ts` does preprocessing (512 x 512 bilinear, ImageNet normalisation), runs the model once, upsamples the
  three probability maps and takes the argmax. WebGPU is tried first, then WebAssembly. Runtime files are served
  from our own origin, with COOP/COEP headers so WebAssembly can use several threads.
* **Benefit.** No server and no CDN dependency. Later visits load from the cache.
* **Limitation.** A 274 MB download. Measured on one machine (12 cores) WebAssembly (about 10 to 15 s per photo) was
  faster than WebGPU (about 20 to 45 s) because INT8 operators are not GPU-accelerated. Private windows cannot store a
  file that large, so the model does not work in Incognito.

## 3. Asynchronous inference with Redis and RQ

* **Problem.** The accurate mode takes about 1.2 s on a T4. A camera or phone should not hold a connection open, and
  uploads can arrive in bursts.
* **Choice.** `POST /v1/checks` validates, stores and enqueues, then returns `202`. Clients poll `GET /v1/checks/{id}`.
* **Implementation.** `backend/ecosort/api/main.py` (`create_check`), `jobs.py` (`process_check`), `worker.py`.
* **Benefit.** Fast API responses, retry-safe jobs, and more workers can be added with `WORKER_REPLICAS`.
* **Limitation.** Polling, not push. A single Redis and a single Postgres are single points of failure. No dead-letter
  handling beyond RQ's failure registry.

## 4. GPU worker model lifecycle

* **Problem.** Loading a 215M-parameter model per job would add many seconds to every photo.
* **Choice.** One long-lived worker process that loads the model once.
* **Implementation.** RQ's `SimpleWorker` runs jobs in the worker process; `get_predictor()` is `lru_cache`d, so the
  model stays in GPU memory between photos. Peak GPU memory is 4.05 GB (`ml/results/inputs/inference_speed_vram_benchmark.csv`).
* **Benefit.** Only the first job pays the load.
* **Limitation.** `SimpleWorker` handles one job at a time per process; throughput scales by adding processes or GPUs.

## 5. Safe checkpoint conversion

* **Problem.** PyTorch `.pt` files are pickles; loading an untrusted one can execute code.
* **Choice.** Convert once, offline, to `safetensors`, and never unpickle on the server.
* **Implementation.** `ml/convert_checkpoint.py` reads the zip with numpy only and refuses any code in the pickle.
  `backend/tests/test_convert.py` checks an exact tensor copy and that a malicious pickle is rejected.
* **Benefit.** The deployed service never runs pickle code.
* **Limitation.** The conversion script is itself a small pickle reader that must be kept correct.

## 6. Replay mode for CPU-only demonstrations

* **Problem.** Reviewers without a GPU still need to run the whole stack.
* **Choice.** `MODEL_BACKEND=replay` returns the saved model mask for the 67 locked-test photos, matched by a
  64 x 36 grey thumbnail distance. Unknown photos are refused with a clear message.
* **Implementation.** `backend/ecosort/inference/replay.py`; the browser has the same matcher in `images.ts`.
* **Benefit.** `docker compose up` works on any laptop and CI can run an end-to-end smoke test.
* **Limitation.** It is a replay, not live inference. The saved masks come from the 5-fold ensemble, which is why
  sample results say `replay:5fold-ensemble-locked-test`.

## 7. Identical Python and TypeScript post-processing

* **Problem.** The browser build and the server must give the same boxes, pick points and decisions.
* **Choice.** Port the post-processing to TypeScript and test it against the Python output.
* **Implementation.** `frontend/src/lib/pipeline.ts` mirrors `backend/ecosort/core/postprocess.py` and `decision.py`
  (8-connected labelling, distance-transform pick point, same sort order). `ml/tools/build_web_fixtures.py` writes
  run-length-encoded masks and Python's answers to `frontend/src/lib/__fixtures__/pipeline_cases.json`; `npm test`
  checks all 67 (187 items).
* **Benefit.** A regression in either language fails a test.
* **Limitation.** The tests cover the 67 saved masks; they say nothing about the model itself.

## 8. Grouped cross-validation

* **Problem.** Photos taken minutes apart look almost identical; a random split leaks near-duplicates into validation
  and inflates scores.
* **Choice.** Group by perceptual hash distance (dHash <= 10) and by time (photos within 90 minutes), then split by group.
* **Implementation.** Recorded in `ml/results/inputs/split_manifest.csv` (columns `group_id`, `split`, `fold`) and
  `run_config.json`. The split was produced in the training notebook (`ml/mask2former-swin-l-segmentation.ipynb`).
* **Benefit.** Honest validation scores.
* **Limitation.** One bin setup, so "different group" still means "same camera and bin".

## 9. Locked-test evaluation

* **Problem.** Choosing a model or threshold on the same photos you report invalidates the report.
* **Choice.** 67 photos set aside before training and evaluated once, after every choice was made.
* **Implementation.** `ml/reproduce_locked_test.py` and `pytest -m gpu` must reproduce 96.41% within 0.05.
* **Benefit.** The headline numbers were not tuned on.
* **Limitation.** Only 18 clean photos, so each one moves specificity by 5.6 points.

## 10. Contamination threshold optimisation

* **Problem.** The notebook's rule (flag at 20 non-organic pixels) wrongly flagged 7 of 18 clean locked-test bins.
* **Choice.** Pick the threshold from out-of-fold predictions on the 383 development photos only: highest specificity
  with sensitivity at or above 95%. Result: 450 px. Photos from 20 to 449 px go to a person.
* **Implementation.** `ml/tune_contamination_rule.py` (CI re-runs it), `backend/ecosort/core/decision.py`.
* **Benefit.** Locked test: same 47 of 48 contaminated bins flagged, clean bins wrongly flagged 7 to 4 of 18.
* **Limitation.** 450 px is specific to the 1152 x 648 input and this camera. 18 clean photos is a small sample.

## 11. Human review of uncertain predictions

* **Problem.** The model misses small items and mislabels some clean bins.
* **Choice.** Three outcomes instead of two, and a review queue with verdicts (`confirmed`, `false_alarm`, `missed`).
* **Implementation.** `Review` table, `POST /v1/checks/{id}/review`, and a keyboard-driven review page.
* **Benefit.** Nothing is acted on automatically, and the dashboard reports how often reviewers agree.
* **Limitation.** Retraining from verdicts is not built; verdicts are only stored.

## 12. Automated regression tests

* **Problem.** Two backends, two languages and a UI can drift apart silently.
* **Choice.** Layered tests: `pytest` (rule boundaries, pieces, pick points, EXIF, converter, API end to end),
  `vitest` (parity on 67 masks), Playwright end-to-end tests with axe accessibility scans of every page.
* **Implementation.** `backend/tests/`, `frontend/src/lib/pipeline.test.ts`, `frontend/e2e/`.
* **Benefit.** Refactors and dependency bumps are checked in minutes.
* **Limitation.** CI runs lint, pytest, the rule re-tuning, typecheck, vitest, the build and a Docker smoke test. The
  Playwright suite is run locally, not in CI. The GPU reproduction test needs a GPU and the dataset.

## 13. Containerised deployment

* **Problem.** The stack has five moving parts that must start in order.
* **Choice.** Docker Compose with health checks; a second file adds the GPU worker, a third adds Prometheus.
* **Implementation.** `docker-compose.yml`, `docker-compose.gpu.yml`, `docker-compose.monitoring.yml`, non-root images.
* **Benefit.** One command to run everything.
* **Limitation.** Compose is a single-host tool. There are no Kubernetes manifests, migrations (tables are created with
  `create_all`) or object storage (files are on a volume).
