"""SQLAlchemy models + session helpers (SQLite by default, any SQL DB via DATABASE_URL)."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone

from sqlalchemy import JSON, Boolean, DateTime, Float, Index, Integer, String, create_engine, event
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

from .config import settings


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


_kwargs = {"connect_args": {"check_same_thread": False}} if settings.database_url.startswith("sqlite") else {}
engine = create_engine(settings.database_url, pool_pre_ping=True, **_kwargs)

if settings.database_url.startswith("sqlite"):
    @event.listens_for(engine, "connect")
    def _sqlite_pragmas(dbapi_conn, _):
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL")
        cur.execute("PRAGMA busy_timeout=5000")
        cur.close()

SessionLocal = sessionmaker(engine, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


class Job(Base):
    __tablename__ = "jobs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    original_name: Mapped[str] = mapped_column(String(255))
    video_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    output_rel: Mapped[str | None] = mapped_column(String(500), nullable=True)  # relative to media dir
    status: Mapped[str] = mapped_column(String(20), default="queued", index=True)  # queued|processing|completed|failed|cancelled
    progress: Mapped[float] = mapped_column(Float, default=0.0)  # 0..100
    error: Mapped[str | None] = mapped_column(String(1000), nullable=True)
    fps: Mapped[float | None] = mapped_column(Float, nullable=True)
    total_frames: Mapped[int | None] = mapped_column(Integer, nullable=True)
    processed_frames: Mapped[int] = mapped_column(Integer, default=0)
    summary: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    started_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)


class Camera(Base):
    __tablename__ = "cameras"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(120))
    source: Mapped[str] = mapped_column(String(500))  # RTSP/HTTP URL, file path, or webcam index
    location: Mapped[str | None] = mapped_column(String(200), nullable=True)
    auto_start: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class Snapshot(Base):
    __tablename__ = "snapshots"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    source_type: Mapped[str] = mapped_column(String(10))  # job | camera
    source_id: Mapped[int] = mapped_column(Integer)
    video_time_s: Mapped[float] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)
    people_in_frame: Mapped[int] = mapped_column(Integer)
    evaluated: Mapped[int] = mapped_column(Integer)
    pending: Mapped[int] = mapped_column(Integer)
    fully_compliant: Mapped[int] = mapped_column(Integer)
    with_violations: Mapped[int] = mapped_column(Integer, default=0)
    unique_total: Mapped[int] = mapped_column(Integer)
    counts: Mapped[dict] = mapped_column(JSON)      # {item: {wearing, missing, unknown}}
    behaviors: Mapped[dict] = mapped_column(JSON, default=dict)  # {eating: n_people, ...}
    __table_args__ = (Index("ix_snap_src", "source_type", "source_id"),)


class Track(Base):
    __tablename__ = "tracks"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    source_type: Mapped[str] = mapped_column(String(10))
    source_id: Mapped[int] = mapped_column(Integer)
    track_id: Mapped[int] = mapped_column(Integer)
    first_seen_s: Mapped[float] = mapped_column(Float)
    last_seen_s: Mapped[float] = mapped_column(Float)
    visible_frames: Mapped[int] = mapped_column(Integer)
    compliant_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    ppe_stats: Mapped[dict] = mapped_column(JSON)   # {item: {wearing_pct, missing_pct}}
    behaviors: Mapped[dict] = mapped_column(JSON, default=dict)  # {eating: frames}
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    __table_args__ = (Index("ix_track_src", "source_type", "source_id"),)


class Violation(Base):
    __tablename__ = "violations"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    source_type: Mapped[str] = mapped_column(String(10))
    source_id: Mapped[int] = mapped_column(Integer)
    track_id: Mapped[int] = mapped_column(Integer)
    violation_type: Mapped[str] = mapped_column(String(30), index=True)  # missing_ppe | eating | drinking
    missing: Mapped[list] = mapped_column(JSON, default=list)
    video_time_s: Mapped[float] = mapped_column(Float)
    image_rel: Mapped[str | None] = mapped_column(String(500), nullable=True)  # relative to media dir
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)
    __table_args__ = (Index("ix_vio_src", "source_type", "source_id"),)


def init_db():
    Base.metadata.create_all(engine)


@contextmanager
def session_scope():
    s = SessionLocal()
    try:
        yield s
        s.commit()
    except Exception:
        s.rollback()
        raise
    finally:
        s.close()


def get_db():
    s = SessionLocal()
    try:
        yield s
    finally:
        s.close()
