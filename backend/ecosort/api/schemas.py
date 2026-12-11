from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class BinOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    site: str
    kind: str
    camera_id: str | None


class BinRename(BaseModel):
    name: str = Field(min_length=1, max_length=120)


class BinIn(BaseModel):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{1,62}$", examples=["hostel-b-kitchen"])
    name: str = Field(min_length=1, max_length=120)
    site: str = ""
    kind: str = "organic"
    camera_id: str | None = None


class ReviewIn(BaseModel):
    verdict: Literal["confirmed", "false_alarm", "missed"]
    reviewer: str = Field(default="", max_length=80)
    note: str = Field(default="", max_length=2000)


class ReviewOut(ReviewIn):
    model_config = ConfigDict(from_attributes=True)

    created_at: datetime


class CheckOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    bin_id: str | None
    source: str
    status: str
    error: str | None
    created_at: datetime
    finished_at: datetime | None
    decision: str | None
    advice: str | None
    non_organic_px: int | None
    non_organic_pct: float | None
    organic_pct: float | None
    pieces_total: int | None
    non_organic_p995: float | None
    aspect_warning: bool
    model_version: str | None
    inference_mode: str | None
    rule_version: str | None
    total_ms: float | None
    result: dict | None
    review: ReviewOut | None = None
    links: dict[str, str] = {}


class CheckList(BaseModel):
    total: int
    items: list[CheckOut]


class Stats(BaseModel):
    checks_total: int
    by_decision: dict[str, int]
    by_bin: list[dict]
    waiting_for_review: int
    reviews: dict[str, int]
    reviewer_confirm_rate_pct: float | None
    median_total_ms: float | None
    failed: int
