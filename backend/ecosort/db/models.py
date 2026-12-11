from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def new_id() -> str:
    return uuid.uuid4().hex


class Base(DeclarativeBase):
    pass


class Bin(Base):
    __tablename__ = "bins"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)  # readable slug, e.g. "hostel-kitchen"
    name: Mapped[str] = mapped_column(String(120))
    site: Mapped[str] = mapped_column(String(120), default="")
    kind: Mapped[str] = mapped_column(String(40), default="organic")
    camera_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    checks: Mapped[list[Check]] = relationship(back_populates="bin")


class Check(Base):
    __tablename__ = "checks"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    bin_id: Mapped[str | None] = mapped_column(ForeignKey("bins.id"), nullable=True, index=True)
    source: Mapped[str] = mapped_column(String(16), default="upload")  # upload | camera
    status: Mapped[str] = mapped_column(String(16), default="queued", index=True)  # queued|running|done|failed
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    # Result (filled by the worker)
    decision: Mapped[str | None] = mapped_column(String(16), nullable=True, index=True)
    advice: Mapped[str | None] = mapped_column(Text, nullable=True)
    non_organic_px: Mapped[int | None] = mapped_column(Integer, nullable=True)
    non_organic_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    organic_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    pieces_total: Mapped[int | None] = mapped_column(Integer, nullable=True)
    non_organic_p995: Mapped[float | None] = mapped_column(Float, nullable=True)
    aspect_warning: Mapped[bool] = mapped_column(Boolean, default=False)
    model_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    inference_mode: Mapped[str | None] = mapped_column(String(16), nullable=True)
    rule_version: Mapped[str | None] = mapped_column(String(40), nullable=True)
    total_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    result: Mapped[dict | None] = mapped_column(JSON, nullable=True)  # full result incl. pieces

    bin: Mapped[Bin | None] = relationship(back_populates="checks")
    review: Mapped[Review | None] = relationship(back_populates="check", uselist=False)

    def key(self, name: str) -> str:
        return f"checks/{self.id}/{name}"


class Review(Base):
    """A person's verdict on a flagged check. Confirmed and corrected checks feed retraining."""

    __tablename__ = "reviews"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    check_id: Mapped[str] = mapped_column(ForeignKey("checks.id"), unique=True, index=True)
    verdict: Mapped[str] = mapped_column(String(16))  # confirmed | false_alarm | missed
    reviewer: Mapped[str] = mapped_column(String(80), default="")
    note: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    check: Mapped[Check] = relationship(back_populates="review")
