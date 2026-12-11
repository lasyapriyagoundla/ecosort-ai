"""GPU worker: loads the model once, then takes checks from the Redis queue.

    python -m ecosort.worker

RQ's default worker forks a child per job, which would reload the 215M
parameter model every time. SimpleWorker runs jobs in this process, so the
model stays in GPU memory between photos.
"""

from __future__ import annotations

import logging

from prometheus_client import start_http_server
from redis import Redis
from rq import Queue, SimpleWorker

from .config import get_settings
from .db.session import init_db
from .inference.registry import get_predictor
from .observability import setup_logging

QUEUE_NAME = "checks"


def main() -> None:
    settings = get_settings()
    setup_logging(settings.log_level)
    log = logging.getLogger("ecosort.worker")
    if not settings.redis_url:
        raise SystemExit("REDIS_URL is not set; without a queue the API runs checks itself.")
    init_db(seed=False)
    predictor = get_predictor()  # load before taking jobs, so the first photo is not slow
    log.info("model loaded: %s", predictor.info())
    start_http_server(9100)  # worker metrics for Prometheus
    conn = Redis.from_url(settings.redis_url)
    SimpleWorker([Queue(QUEUE_NAME, connection=conn)], connection=conn).work(with_scheduler=False)


if __name__ == "__main__":
    main()
