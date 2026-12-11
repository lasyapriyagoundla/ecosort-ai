"""Runtime settings, read once from environment variables.

Every setting has a safe default so the test suite and the demo run with no
configuration at all. See `.env.example` for the production values.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache


def _env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


def _env_int(name: str, default: int) -> int:
    return int(_env(name, str(default)))  # type: ignore[arg-type]


def _env_list(name: str, default: str) -> list[str]:
    raw = _env(name, default) or ""
    return [item.strip() for item in raw.split(",") if item.strip()]


@dataclass(frozen=True)
class Settings:
    # Storage and services
    database_url: str = "sqlite:///./data/ecosort.db"
    redis_url: str | None = None  # None means checks run inside the API process
    storage_dir: str = "./data/storage"

    # Model
    model_backend: str = "replay"  # mask2former | replay | stub
    checkpoint_dir: str = "./checkpoints/fold_0"
    inference_mode: str = "accurate"  # accurate | standard | fast
    device: str = "cuda"
    replay_dir: str = "./demo/samples"

    # Contamination rule (pixel counts measured on the 1152 x 648 model input)
    rule_clean_below_px: int = 20
    rule_flag_at_px: int = 450

    # API
    max_upload_mb: int = 15
    api_key: str | None = None  # when set, every write endpoint needs X-API-Key
    cors_origins: list[str] = field(default_factory=lambda: ["*"])
    log_level: str = "INFO"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings(
        database_url=_env("DATABASE_URL", Settings.database_url),  # type: ignore[arg-type]
        redis_url=_env("REDIS_URL"),
        storage_dir=_env("STORAGE_DIR", Settings.storage_dir),  # type: ignore[arg-type]
        model_backend=_env("MODEL_BACKEND", Settings.model_backend),  # type: ignore[arg-type]
        checkpoint_dir=_env("CHECKPOINT_DIR", Settings.checkpoint_dir),  # type: ignore[arg-type]
        inference_mode=_env("INFERENCE_MODE", Settings.inference_mode),  # type: ignore[arg-type]
        device=_env("DEVICE", Settings.device),  # type: ignore[arg-type]
        replay_dir=_env("REPLAY_DIR", Settings.replay_dir),  # type: ignore[arg-type]
        rule_clean_below_px=_env_int("RULE_CLEAN_BELOW_PX", Settings.rule_clean_below_px),
        rule_flag_at_px=_env_int("RULE_FLAG_AT_PX", Settings.rule_flag_at_px),
        max_upload_mb=_env_int("MAX_UPLOAD_MB", Settings.max_upload_mb),
        api_key=_env("API_KEY"),
        cors_origins=_env_list("CORS_ORIGINS", "*"),
        log_level=_env("LOG_LEVEL", "INFO"),  # type: ignore[arg-type]
    )
