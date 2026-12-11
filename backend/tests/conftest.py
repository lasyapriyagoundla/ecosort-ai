"""Test settings: SQLite in a temp folder, the test-only stub model, no Redis."""

import os
import tempfile
from pathlib import Path

_tmp = Path(tempfile.mkdtemp(prefix="ecosort-test-"))
os.environ.setdefault("DATABASE_URL", f"sqlite:///{_tmp / 'test.db'}")
os.environ.setdefault("STORAGE_DIR", str(_tmp / "storage"))
os.environ.setdefault("MODEL_BACKEND", "stub")
os.environ.setdefault("REPLAY_DIR", str(Path(__file__).resolve().parents[2] / "demo" / "samples"))
os.environ.pop("REDIS_URL", None)
os.environ.pop("API_KEY", None)
