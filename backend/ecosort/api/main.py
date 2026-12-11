"""EcoSort AI HTTP API.

    uvicorn ecosort.api.main:app --host 0.0.0.0 --port 8000

Interactive docs at /docs. Uploads are validated and stored, then the check is
queued for the GPU worker; clients poll GET /v1/checks/{id} until status is
"done" (cameras do not wait, so nothing blocks on the 1.3 s model call).
"""

from __future__ import annotations

import json
import logging
import os
import secrets
import statistics
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session, selectinload

from .. import __version__
from ..config import get_settings
from ..core.preprocess import InvalidImage, decode_image
from ..db.models import Bin, Check, Review
from ..db.session import DEFAULT_BINS, get_db, init_db
from ..jobs import get_rule, process_check
from ..observability import QUEUE_DEPTH, REQUEST_SECONDS, REQUESTS, REVIEWS, setup_logging
from ..storage import LocalStorage
from .schemas import BinIn, BinOut, BinRename, CheckList, CheckOut, ReviewIn, Stats

log = logging.getLogger("ecosort.api")
REGISTRY_FILE = Path(__file__).resolve().parents[1] / "model_registry.json"
ASSETS = {"photo.jpg": "image/jpeg", "overlay.png": "image/png", "mask.png": "image/png"}
FLAGGED = ("contaminated", "needs_review")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    setup_logging(settings.log_level)
    init_db(seed=True)
    app.state.storage = LocalStorage(settings.storage_dir)
    app.state.queue = None
    if settings.redis_url:
        from redis import Redis
        from rq import Queue

        app.state.queue = Queue("checks", connection=Redis.from_url(settings.redis_url))
    log.info("api ready (queue: %s, backend: %s)", bool(app.state.queue), settings.model_backend)
    yield


app = FastAPI(
    title="EcoSort AI API",
    version=__version__,
    description="Finds non-organic (dry) waste in photos of organic (wet) waste bins with Mask2Former Swin-L.",
    lifespan=lifespan,
    root_path=os.environ.get("ROOT_PATH", ""),  # "/api" behind the nginx proxy, so /api/docs works
)
app.add_middleware(
    CORSMiddleware, allow_origins=get_settings().cors_origins, allow_methods=["*"], allow_headers=["*"]
)


@app.middleware("http")
async def observe(request: Request, call_next):
    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        response.headers["x-request-id"] = request_id
        return response
    finally:
        route = getattr(request.scope.get("route"), "path", "unmatched")  # template, not the raw URL
        elapsed = time.perf_counter() - start
        REQUESTS.labels(request.method, route, str(status)).inc()
        REQUEST_SECONDS.labels(request.method, route).observe(elapsed)
        if route not in ("/metrics", "/healthz"):
            log.info("request", extra={"request_id": request_id, "route": route, "status": status,
                                       "ms": round(1000 * elapsed, 1)})


def require_key(x_api_key: str | None = Header(default=None)) -> None:
    expected = get_settings().api_key
    if expected and not (x_api_key and secrets.compare_digest(x_api_key, expected)):
        raise HTTPException(401, "Missing or wrong X-API-Key header.")


def to_out(check: Check) -> CheckOut:
    out = CheckOut.model_validate(check)
    if check.status == "done":
        out.links = {name.split(".")[0]: f"/v1/checks/{check.id}/{name}" for name in ASSETS}
    return out


def get_check_or_404(db: Session, check_id: str) -> Check:
    check = db.scalar(select(Check).options(selectinload(Check.review)).where(Check.id == check_id))
    if check is None:
        raise HTTPException(404, "Check not found.")
    return check


# ---------------------------------------------------------------- health
@app.get("/healthz", tags=["health"])
def healthz() -> dict:
    return {"status": "ok", "version": __version__}


@app.get("/readyz", tags=["health"])
def readyz(request: Request, db: Session = Depends(get_db)):
    problems = []
    try:
        db.execute(text("SELECT 1"))
    except Exception:
        problems.append("database")
    queue = request.app.state.queue
    if queue is not None:
        try:
            queue.connection.ping()
        except Exception:
            problems.append("redis")
    if problems:
        return JSONResponse({"status": "not ready", "failing": problems}, status_code=503)
    return {"status": "ready"}


@app.get("/metrics", include_in_schema=False)
def metrics(request: Request) -> Response:
    queue = request.app.state.queue
    if queue is not None:
        try:
            QUEUE_DEPTH.set(queue.count)
        except Exception:
            pass
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


# ---------------------------------------------------------------- bins
@app.get("/v1/bins", response_model=list[BinOut], tags=["bins"])
def list_bins(db: Session = Depends(get_db)):
    return db.scalars(select(Bin).order_by(Bin.name)).all()


@app.post("/v1/bins", response_model=BinOut, status_code=201, tags=["bins"], dependencies=[Depends(require_key)])
def create_bin(body: BinIn, db: Session = Depends(get_db)):
    if db.get(Bin, body.id):
        raise HTTPException(409, "A bin with this id already exists.")
    bin_ = Bin(**body.model_dump())
    db.add(bin_)
    return bin_


DEFAULT_BIN_IDS = {b[0] for b in DEFAULT_BINS}


def get_user_bin(db: Session, bin_id: str) -> Bin:
    """A bin the user added. The built-in bins are read-only."""
    if bin_id in DEFAULT_BIN_IDS:
        raise HTTPException(403, "The built-in bins cannot be changed.")
    bin_ = db.get(Bin, bin_id)
    if bin_ is None:
        raise HTTPException(404, "Bin not found.")
    return bin_


@app.patch("/v1/bins/{bin_id}", response_model=BinOut, tags=["bins"], dependencies=[Depends(require_key)])
def rename_bin(bin_id: str, body: BinRename, db: Session = Depends(get_db)):
    bin_ = get_user_bin(db, bin_id)
    bin_.name = body.name
    return bin_


@app.delete("/v1/bins/{bin_id}", status_code=204, tags=["bins"], dependencies=[Depends(require_key)])
def delete_bin(bin_id: str, db: Session = Depends(get_db)):
    """Delete a user bin. Its past checks stay, with no bin."""
    bin_ = get_user_bin(db, bin_id)
    for check in db.scalars(select(Check).where(Check.bin_id == bin_id)).all():
        check.bin_id = None
    db.flush()
    db.delete(bin_)
    return Response(status_code=204)


# ---------------------------------------------------------------- checks
@app.post("/v1/checks", response_model=CheckOut, status_code=202, tags=["checks"],
          dependencies=[Depends(require_key)])
async def create_check(
    request: Request,
    background: BackgroundTasks,
    file: UploadFile = File(..., description="JPEG, PNG or WebP photo of an open bin"),
    bin_id: str | None = Form(default=None),
    source: Literal["upload", "camera"] = Form(default="upload"),
    db: Session = Depends(get_db),
):
    limit = get_settings().max_upload_mb * 1024 * 1024
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"Photo is larger than {get_settings().max_upload_mb} MB.")
    try:
        await run_in_threadpool(decode_image, data)  # refuse non-photos now, not later in the worker
    except InvalidImage as exc:
        raise HTTPException(422, str(exc)) from exc
    if bin_id and db.get(Bin, bin_id) is None:
        raise HTTPException(404, f"Unknown bin {bin_id!r}.")

    check = Check(bin_id=bin_id, source=source)
    db.add(check)
    db.flush()
    request.app.state.storage.put(check.key("upload"), data)
    db.commit()  # the worker must see the row before it gets the job

    queue = request.app.state.queue
    if queue is not None:
        queue.enqueue("ecosort.jobs.process_check", check.id, job_timeout=600, result_ttl=3600, failure_ttl=86400)
    else:
        background.add_task(process_check, check.id)
    return to_out(check)


@app.get("/v1/checks", response_model=CheckList, tags=["checks"])
def list_checks(
    db: Session = Depends(get_db),
    bin_id: str | None = None,
    decision: Literal["clean", "needs_review", "contaminated"] | None = None,
    status: Literal["queued", "running", "done", "failed"] | None = None,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
):
    query = select(Check)
    if bin_id:
        query = query.where(Check.bin_id == bin_id)
    if decision:
        query = query.where(Check.decision == decision)
    if status:
        query = query.where(Check.status == status)
    total = db.scalar(select(func.count()).select_from(query.subquery())) or 0
    rows = db.scalars(
        query.options(selectinload(Check.review)).order_by(Check.created_at.desc()).limit(limit).offset(offset)
    ).all()
    return CheckList(total=total, items=[to_out(c) for c in rows])


@app.get("/v1/checks/{check_id}", response_model=CheckOut, tags=["checks"])
def get_check(check_id: str, db: Session = Depends(get_db)):
    return to_out(get_check_or_404(db, check_id))


@app.get("/v1/checks/{check_id}/{asset}", tags=["checks"], responses={200: {"content": {"image/png": {}}}})
def get_asset(check_id: str, asset: str, request: Request, db: Session = Depends(get_db)):
    if asset not in ASSETS:
        raise HTTPException(404, "Unknown file.")
    check = get_check_or_404(db, check_id)
    if check.status != "done":
        raise HTTPException(409, f"Check is {check.status}; files appear when it is done.")
    data = request.app.state.storage.get(check.key(asset))
    return Response(data, media_type=ASSETS[asset], headers={"Cache-Control": "public, max-age=31536000, immutable"})


# ---------------------------------------------------------------- review loop
@app.get("/v1/review-queue", response_model=CheckList, tags=["review"])
def review_queue(db: Session = Depends(get_db), limit: int = Query(default=50, ge=1, le=200)):
    query = (
        select(Check)
        .outerjoin(Review)
        .where(Check.status == "done", Check.decision.in_(FLAGGED), Review.id.is_(None))
    )
    total = db.scalar(select(func.count()).select_from(query.subquery())) or 0
    rows = db.scalars(query.options(selectinload(Check.review)).order_by(Check.created_at.asc()).limit(limit)).all()
    return CheckList(total=total, items=[to_out(c) for c in rows])


@app.post("/v1/checks/{check_id}/review", response_model=CheckOut, tags=["review"],
          dependencies=[Depends(require_key)])
def review_check(check_id: str, body: ReviewIn, db: Session = Depends(get_db)):
    check = get_check_or_404(db, check_id)
    if check.status != "done":
        raise HTTPException(409, "Only finished checks can be reviewed.")
    if check.review is None:
        check.review = Review(check_id=check.id, **body.model_dump())
    else:  # a reviewer may change their mind; the latest verdict counts
        for key, value in body.model_dump().items():
            setattr(check.review, key, value)
    db.flush()
    REVIEWS.labels(body.verdict).inc()
    return to_out(check)


# ---------------------------------------------------------------- dashboard
@app.get("/v1/stats", response_model=Stats, tags=["dashboard"])
def stats(db: Session = Depends(get_db)):
    by_decision = dict(
        db.execute(select(Check.decision, func.count()).where(Check.status == "done").group_by(Check.decision)).all()
    )
    rows = db.execute(
        select(Check.bin_id, Check.decision, func.count())
        .where(Check.status == "done")
        .group_by(Check.bin_id, Check.decision)
    ).all()
    per_bin: dict[str, dict[str, int]] = {}
    for bin_id, decision, n in rows:
        per_bin.setdefault(bin_id or "none", {"clean": 0, "needs_review": 0, "contaminated": 0})[decision] = n
    by_bin = [
        {"bin_id": b, **counts, "total": sum(counts.values()),
         "flag_rate_pct": round(100 * counts["contaminated"] / max(1, sum(counts.values())), 1)}
        for b, counts in sorted(per_bin.items())
    ]
    reviews = dict(db.execute(select(Review.verdict, func.count()).group_by(Review.verdict)).all())
    judged = reviews.get("confirmed", 0) + reviews.get("false_alarm", 0)
    waiting = db.scalar(
        select(func.count()).select_from(Check).outerjoin(Review)
        .where(Check.status == "done", Check.decision.in_(FLAGGED), Review.id.is_(None))
    ) or 0
    recent_ms = db.scalars(
        select(Check.total_ms).where(Check.total_ms.is_not(None)).order_by(Check.created_at.desc()).limit(500)
    ).all()
    return Stats(
        checks_total=sum(by_decision.values()),
        by_decision={k: by_decision.get(k, 0) for k in ("clean", "needs_review", "contaminated")},
        by_bin=by_bin,
        waiting_for_review=waiting,
        reviews={k: reviews.get(k, 0) for k in ("confirmed", "false_alarm", "missed")},
        reviewer_confirm_rate_pct=round(100 * reviews.get("confirmed", 0) / judged, 1) if judged else None,
        median_total_ms=round(statistics.median(recent_ms), 1) if recent_ms else None,
        failed=db.scalar(select(func.count()).select_from(Check).where(Check.status == "failed")) or 0,
    )


@app.get("/v1/model", tags=["model"])
def model_info() -> dict:
    s = get_settings()
    registry = json.loads(REGISTRY_FILE.read_text())
    return {
        "serving": {"backend": s.model_backend, "inference_mode": s.inference_mode, "rule": get_rule().to_dict()},
        **registry,
    }


# ---------------------------------------------------------------- demo helpers
def _demo_manifest() -> dict:
    path = Path(get_settings().replay_dir) / "manifest.json"
    if not path.exists():
        raise HTTPException(404, "Demo samples are not installed.")
    return json.loads(path.read_text())


@app.get("/v1/demo/samples", tags=["demo"])
def demo_samples() -> list[dict]:
    """The 67 locked-test photos, for the demo, the camera simulator and the load test."""
    keep = ("id", "image_id", "img_type", "truth_has_non_organic")
    return [{k: s[k] for k in keep} for s in _demo_manifest()["samples"]]


@app.get("/v1/demo/samples/{sample_id}.jpg", tags=["demo"])
def demo_photo(sample_id: str) -> Response:
    sample = next((s for s in _demo_manifest()["samples"] if s["id"] == sample_id), None)
    if sample is None:
        raise HTTPException(404, "Unknown sample.")
    data = (Path(get_settings().replay_dir) / sample["photo"]).read_bytes()
    return Response(data, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=86400"})
