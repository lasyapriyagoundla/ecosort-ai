from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from ..config import get_settings
from .models import Base, Bin

DEFAULT_BINS = [
    ("household-kitchen", "Household kitchen bin", "Homes and residential", None),
    ("apartment-shared", "Apartment / society shared wet-waste bin", "Homes and residential", None),
    ("home-composter", "Home composter (before adding waste)", "Homes and residential", None),
    ("hostel-kitchen", "Hostel / dormitory kitchen", "Education and workplaces", "CAM-01"),
    ("cafeteria", "Cafeteria / canteen", "Education and workplaces", "CAM-02"),
    ("office-pantry", "Office pantry", "Education and workplaces", None),
    ("restaurant-kitchen", "Restaurant kitchen", "Food and hospitality", "CAM-03"),
    ("hotel-buffet", "Hotel / banquet buffet waste", "Food and hospitality", None),
    ("event-catering", "Event or wedding catering waste", "Food and hospitality", None),
    ("food-court", "Food court", "Food and hospitality", None),
    ("vegetable-market", "Fruit and vegetable market", "Food and hospitality", None),
    ("hospital-kitchen", "Hospital kitchen (food waste only)", "Institutions", None),
    ("community-kitchen", "Community / temple kitchen", "Institutions", None),
    ("street-collection", "Street or ward collection point", "City collection and processing", None),
    ("collection-vehicle", "Collection vehicle before unloading", "City collection and processing", None),
    ("compost-intake", "Compost plant intake", "City collection and processing", "CAM-04"),
    ("biogas-intake", "Biogas plant intake", "City collection and processing", None),
]


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    url = get_settings().database_url
    kwargs: dict = {"pool_pre_ping": True}
    if url.startswith("sqlite"):
        db_path = url.split("///", 1)[-1]
        if db_path and db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        kwargs["connect_args"] = {"check_same_thread": False}
    return create_engine(url, **kwargs)


@lru_cache(maxsize=1)
def _factory() -> sessionmaker[Session]:
    return sessionmaker(bind=get_engine(), expire_on_commit=False)


@contextmanager
def session_scope() -> Iterator[Session]:
    session = _factory()()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_db() -> Iterator[Session]:
    """FastAPI dependency."""
    with session_scope() as session:
        yield session


def init_db(seed: bool = True) -> None:
    """Create tables and the four demo bins. Use Alembic once the schema starts changing."""
    Base.metadata.create_all(get_engine())
    if not seed:
        return
    with session_scope() as s:
        for bin_id, name, site, cam in DEFAULT_BINS:
            if s.get(Bin, bin_id) is None:
                s.add(Bin(id=bin_id, name=name, site=site, camera_id=cam))
