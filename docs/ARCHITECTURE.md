# Architecture

All diagrams describe code that is in this repository. Two things run from the same React app:

* **Browser demo** (public, on Vercel): no server, everything in the visitor's browser.
* **Full stack** (Docker Compose, run locally): FastAPI, Redis, a worker, PostgreSQL. This is **not** deployed publicly.

## A. System overview

```mermaid
flowchart LR
  subgraph Browser["Browser demo (Vercel, public)"]
    UI[React + TypeScript app]
    TS[pipeline.ts<br/>pieces, pick points, rule]
    IDB[(IndexedDB<br/>checks, reviews)]
    WK[Web Worker<br/>ONNX Runtime Web]
    CS[(Cache Storage<br/>274 MB INT8 model)]
    UI --> TS --> IDB
    UI --> WK
    WK --- CS
  end
  subgraph Stack["Full stack (docker compose, local)"]
    NGINX[nginx<br/>static app + /api proxy] --> API[FastAPI]
    CAM[Camera or phone] -->|POST /v1/checks| API
    API --> FS[(File storage)]
    API --> PG[(PostgreSQL)]
    API -->|enqueue| RQ[(Redis queue)]
    RQ --> W[Worker<br/>Mask2Former or replay]
    W --> CORE[core: pieces, pick points, rule]
    CORE --> PG
    CORE --> FS
    API -. /metrics .-> PROM[Prometheus<br/>optional]
  end
  HF[(Hugging Face<br/>INT8 ONNX file)] -->|one-time download| CS
```

## B. Browser-only inference

```mermaid
flowchart TD
  A[Photo chosen or sample clicked] --> B[toModelInput: EXIF rotate,<br/>resize to 1152 x 648]
  B --> C{Matches one of the 67<br/>locked-test photos?<br/>64 x 36 thumbnail distance}
  C -- yes --> D[Replay: saved model mask<br/>from the 5-fold ensemble]
  C -- no --> E{On-device model<br/>downloaded?}
  E -- no --> F[Info message with a<br/>Download model button]
  E -- yes --> G[Web Worker: resize to 512 x 512,<br/>INT8 ONNX, one pass,<br/>resize probabilities back, argmax]
  D --> H[summarize: shares, pieces,<br/>pick points, 3-way rule]
  G --> H
  H --> I[tint + draw boxes on a canvas]
  I --> J[(IndexedDB: photo, overlay, result)]
  J --> K[Result, Review, History, Dashboard]
```

The engine is WebGPU when the browser has it, otherwise WebAssembly (multithreaded when the page is cross-origin
isolated, single-threaded otherwise). See `frontend/src/lib/onDevice.ts` and `onDevice.worker.ts`.

## C. Full-stack inference

```mermaid
sequenceDiagram
  participant C as Client (camera or web app)
  participant A as FastAPI
  participant S as File storage
  participant D as PostgreSQL
  participant Q as Redis (RQ)
  participant W as Worker
  C->>A: POST /v1/checks (photo, bin_id, source)
  A->>A: size limit, decode, minimum size
  A->>D: insert check (status queued)
  A->>S: store upload
  A->>Q: enqueue process_check(id)
  A-->>C: 202 + check id
  Q->>W: job
  W->>S: read upload
  W->>W: run_check: preprocess, predict, pieces, rule, overlay
  W->>S: photo.jpg, overlay.png, mask.png
  W->>D: status done, decision, result JSON
  C->>A: GET /v1/checks/{id} (poll)
  A-->>C: decision, advice, pieces, links
```

Without Redis (`queue` is `None`) the API runs the same `process_check` as a background task, which is how the
unit tests exercise the whole path.

## D. Human-in-the-loop review

```mermaid
stateDiagram-v2
  [*] --> Queued: upload
  Queued --> Running: worker takes the job
  Running --> Failed: bad photo or error
  Running --> Clean: under 20 px non-organic
  Running --> NeedsReview: 20 to 449 px
  Running --> Contaminated: 450 px or more
  Clean --> [*]
  NeedsReview --> Reviewed: reviewer verdict
  Contaminated --> Reviewed: reviewer verdict
  Reviewed --> [*]: confirmed, false_alarm or missed
```

Reviewer verdicts are stored with the check. The dashboard reports the reviewer confirm rate. Using verdicts as
new training data is planned, not built.

## E. Model training and evaluation

```mermaid
flowchart LR
  DS[TU Wien dataset<br/>450 photos + masks] --> SPLIT[Grouped split:<br/>dHash near-duplicates and<br/>90-minute time groups]
  SPLIT --> TEST[Locked test<br/>67 photos]
  SPLIT --> DEV[Development<br/>383 photos]
  DEV --> CV[5-fold grouped CV<br/>Mask2Former Swin-L]
  CV --> OOF[Out-of-fold predictions]
  OOF --> TUNE[Rule tuning:<br/>ml/tune_contamination_rule.py]
  CV --> F0[fold_0 best epoch 23]
  F0 --> LOCK[Locked-test evaluation, once]
  TUNE --> LOCK
  F0 --> CONV[convert_checkpoint.py<br/>safetensors, no pickle]
  CONV --> GPU[GPU worker]
  F0 --> ONNX[INT8 ONNX export<br/>274 MB]
  ONNX --> BR[Browser]
```

Training ran in Kaggle notebooks (T4). The code is in `ml/mask2former-swin-l-segmentation.ipynb` (with outputs) and the plain-Python
export `ml/train_mask2former_swinl_kaggle.py`; the result files are in `ml/results/inputs/`.

## F. API request lifecycle

```mermaid
flowchart TD
  R[HTTP request] --> M[Middleware: request id,<br/>Prometheus counters, JSON log]
  M --> K{Write endpoint?}
  K -- yes --> AUTH{API_KEY set?}
  AUTH -- yes, header wrong --> E401[401]
  AUTH -- no or correct --> H[Handler]
  K -- no --> H
  H --> V{Valid?}
  V -- too large --> E413[413]
  V -- not a photo --> E422[422]
  V -- unknown bin --> E404[404]
  V -- ok --> DB[(PostgreSQL / storage / queue)]
  DB --> OUT[Pydantic response model]
```
