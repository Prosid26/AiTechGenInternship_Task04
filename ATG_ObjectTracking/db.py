"""SQLAlchemy 2.0 database layer with PostgreSQL normalization and SQLite fallback."""

from __future__ import annotations

import logging
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Generator, Iterator, Optional

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Engine,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    event,
    select,
    text,
)
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    Session,
    mapped_column,
    relationship,
    sessionmaker,
)

from backend_config import get_config

logger = logging.getLogger(__name__)


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def normalize_database_url(raw_url: Optional[str]) -> str:
    """Normalize postgres:// and postgresql:// URLs to SQLAlchemy psycopg v3 dialect."""
    url = (raw_url or "").strip()
    if not url:
        return ""
    if url.startswith("postgres://"):
        return "postgresql+psycopg://" + url[len("postgres://") :]
    if url.startswith("postgresql://"):
        return "postgresql+psycopg://" + url[len("postgresql://") :]
    return url


def _build_sqlite_url(sqlite_path: Path) -> str:
    sqlite_path.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{sqlite_path.as_posix()}"


class Base(DeclarativeBase):
    """Declarative base for all ORM models."""


class DetectionSession(Base):
    __tablename__ = "detection_sessions"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=lambda: uuid.uuid4().hex[:12])
    name: Mapped[str] = mapped_column(String(255), nullable=False, default="Untitled Session")
    source_type: Mapped[str] = mapped_column(String(64), nullable=False, default="video")
    source_name: Mapped[str] = mapped_column(String(512), nullable=False, default="")
    model_name: Mapped[str] = mapped_column(String(128), nullable=False, default="yolo11n.pt")
    task_type: Mapped[str] = mapped_column(String(32), nullable=False, default="detect")
    tracker_type: Mapped[str] = mapped_column(String(32), nullable=False, default="bytetrack")
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="created")
    conf_threshold: Mapped[float] = mapped_column(Float, nullable=False, default=0.35)
    iou_threshold: Mapped[float] = mapped_column(Float, nullable=False, default=0.45)
    imgsz: Mapped[int] = mapped_column(Integer, nullable=False, default=416)
    frame_width: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    frame_height: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    fps: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    total_frames: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    processed_frames: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    unique_tracks: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    total_detections: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    avg_processing_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    pixels_per_meter: Mapped[float] = mapped_column(Float, nullable=False, default=18.0)
    video_path: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    heatmap_path: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    summary_json: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow
    )
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    events: Mapped[list["AnalyticsEvent"]] = relationship(
        back_populates="session",
        cascade="all, delete-orphan",
        lazy="selectin",
    )

    def to_dict(self, include_summary: bool = True) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "id": self.id,
            "name": self.name,
            "source_type": self.source_type,
            "source_name": self.source_name,
            "model_name": self.model_name,
            "task_type": self.task_type,
            "tracker_type": self.tracker_type,
            "status": self.status,
            "conf_threshold": self.conf_threshold,
            "iou_threshold": self.iou_threshold,
            "imgsz": self.imgsz,
            "frame_width": self.frame_width,
            "frame_height": self.frame_height,
            "fps": round(self.fps, 2),
            "total_frames": self.total_frames,
            "processed_frames": self.processed_frames,
            "unique_tracks": self.unique_tracks,
            "total_detections": self.total_detections,
            "avg_processing_ms": round(self.avg_processing_ms, 2),
            "pixels_per_meter": self.pixels_per_meter,
            "video_path": self.video_path,
            "heatmap_path": self.heatmap_path,
            "has_video": bool(self.video_path and Path(self.video_path).exists()),
            "has_heatmap": bool(self.heatmap_path and Path(self.heatmap_path).exists()),
            "error_message": self.error_message,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
        }
        if include_summary:
            payload["summary"] = self.summary_json or {}
        return payload


class AnalyticsEvent(Base):
    __tablename__ = "analytics_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[Optional[str]] = mapped_column(
        String(64),
        ForeignKey("detection_sessions.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    event_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    severity: Mapped[str] = mapped_column(String(32), nullable=False, default="info")
    track_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    class_name: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    zone_name: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    direction: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    message: Mapped[str] = mapped_column(Text, nullable=False, default="")
    frame_index: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    timestamp_sec: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    metadata_json: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)

    session: Mapped[Optional[DetectionSession]] = relationship(back_populates="events")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "session_id": self.session_id,
            "event_type": self.event_type,
            "severity": self.severity,
            "track_id": self.track_id,
            "class_name": self.class_name,
            "zone_name": self.zone_name,
            "direction": self.direction,
            "message": self.message,
            "frame_index": self.frame_index,
            "timestamp_sec": round(self.timestamp_sec, 3),
            "metadata": self.metadata_json or {},
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class ModelConfig(Base):
    __tablename__ = "model_configs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(128), unique=True, nullable=False)
    model_file: Mapped[str] = mapped_column(String(128), nullable=False)
    task_type: Mapped[str] = mapped_column(String(32), nullable=False, default="detect")
    tracker_type: Mapped[str] = mapped_column(String(32), nullable=False, default="bytetrack")
    imgsz: Mapped[int] = mapped_column(Integer, nullable=False, default=416)
    conf_threshold: Mapped[float] = mapped_column(Float, nullable=False, default=0.35)
    iou_threshold: Mapped[float] = mapped_column(Float, nullable=False, default=0.45)
    class_filter_json: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    pixels_per_meter: Mapped[float] = mapped_column(Float, nullable=False, default=18.0)
    is_default: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    last_benchmark_ms: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    notes: Mapped[str] = mapped_column(Text, nullable=False, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow
    )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "model_file": self.model_file,
            "task_type": self.task_type,
            "tracker_type": self.tracker_type,
            "imgsz": self.imgsz,
            "conf_threshold": self.conf_threshold,
            "iou_threshold": self.iou_threshold,
            "class_filter": self.class_filter_json or [],
            "pixels_per_meter": self.pixels_per_meter,
            "is_default": self.is_default,
            "last_benchmark_ms": self.last_benchmark_ms,
            "notes": self.notes,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }


class ZonePreset(Base):
    __tablename__ = "zone_presets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(128), unique=True, nullable=False)
    preset_type: Mapped[str] = mapped_column(String(32), nullable=False, default="polygon")
    geometry_json: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    color: Mapped[str] = mapped_column(String(16), nullable=False, default="#38bdf8")
    alert_threshold: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    dwell_alert_sec: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    direction_labels_json: Mapped[Dict[str, str]] = mapped_column(
        JSON, nullable=False, default=lambda: {"in": "IN", "out": "OUT"}
    )
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow
    )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "preset_type": self.preset_type,
            "geometry": self.geometry_json or {},
            "color": self.color,
            "alert_threshold": self.alert_threshold,
            "dwell_alert_sec": self.dwell_alert_sec,
            "direction_labels": self.direction_labels_json or {"in": "IN", "out": "OUT"},
            "is_active": self.is_active,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }


# Runtime engine state (initialized lazily or explicitly via init_db()).
_engine: Optional[Engine] = None
_SessionLocal: Optional[sessionmaker[Session]] = None
_active_backend: str = "uninitialized"
_active_url_masked: str = ""


def _configure_sqlite_pragmas(engine: Engine) -> None:
    @event.listens_for(engine, "connect")
    def _set_sqlite_pragma(dbapi_connection: Any, _connection_record: Any) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA journal_mode=WAL;")
        cursor.execute("PRAGMA foreign_keys=ON;")
        cursor.execute("PRAGMA busy_timeout=5000;")
        cursor.close()


def _mask_url(url: str) -> str:
    if "@" not in url:
        return url
    prefix, suffix = url.split("@", 1)
    if "://" in prefix:
        scheme = prefix.split("://", 1)[0]
        return f"{scheme}://***@{suffix}"
    return f"***@{suffix}"


def _create_engine_for_url(url: str) -> Engine:
    if url.startswith("sqlite"):
        engine = create_engine(
            url,
            future=True,
            connect_args={"check_same_thread": False},
        )
        _configure_sqlite_pragmas(engine)
        return engine

    return create_engine(
        url,
        future=True,
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=10,
        pool_recycle=1800,
    )


def init_db(database_url: Optional[str] = None, seed_defaults: bool = True) -> Engine:
    """Initialize SQLAlchemy engine, create schema tables, and seed optional presets."""
    global _engine, _SessionLocal, _active_backend, _active_url_masked

    cfg = get_config()
    cfg.ensure_dirs()

    normalized = normalize_database_url(database_url if database_url is not None else cfg.database_url)
    sqlite_url = _build_sqlite_url(cfg.sqlite_path)

    engine: Optional[Engine] = None
    backend = "sqlite"
    chosen_url = sqlite_url

    if normalized:
        try:
            candidate = _create_engine_for_url(normalized)
            with candidate.connect() as conn:
                conn.execute(text("SELECT 1"))
            engine = candidate
            backend = "sqlite" if normalized.startswith("sqlite") else "postgresql"
            chosen_url = normalized
        except Exception as exc:
            if not cfg.allow_sqlite_fallback:
                raise RuntimeError(f"Failed to connect to DATABASE_URL and SQLite fallback disabled: {exc}") from exc
            logger.warning("Database connection failed (%s); falling back to SQLite at %s", exc, cfg.sqlite_path)
    elif not cfg.allow_sqlite_fallback:
        raise RuntimeError("DATABASE_URL is empty and VISION_ALLOW_SQLITE_FALLBACK is disabled.")

    if engine is None:
        engine = _create_engine_for_url(sqlite_url)
        backend = "sqlite"
        chosen_url = sqlite_url

    Base.metadata.create_all(bind=engine)
    _engine = engine
    _SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
    _active_backend = backend
    _active_url_masked = _mask_url(chosen_url)

    if seed_defaults:
        _seed_default_records()

    logger.info("Database initialized (%s): %s", _active_backend, _active_url_masked)
    return engine


def _seed_default_records() -> None:
    if _SessionLocal is None:
        return
    with get_db_session() as session:
        existing_models = session.execute(select(ModelConfig).limit(1)).first()
        if existing_models is None:
            session.add_all(
                [
                    ModelConfig(
                        name="YOLO11n Fast CPU",
                        model_file="yolo11n.pt",
                        task_type="detect",
                        tracker_type="bytetrack",
                        imgsz=416,
                        conf_threshold=0.35,
                        iou_threshold=0.45,
                        pixels_per_meter=18.0,
                        is_default=True,
                        notes="Default low-RAM preset optimized for laptops and Render free tier.",
                    ),
                    ModelConfig(
                        name="YOLOv8n Re-ID BoT-SORT",
                        model_file="yolov8n.pt",
                        task_type="detect",
                        tracker_type="botsort",
                        imgsz=416,
                        conf_threshold=0.35,
                        iou_threshold=0.45,
                        pixels_per_meter=18.0,
                        is_default=False,
                        notes="Combines YOLOv8n detection with HSV appearance histogram Re-ID.",
                    ),
                ]
            )

        existing_zones = session.execute(select(ZonePreset).limit(1)).first()
        if existing_zones is None:
            session.add_all(
                [
                    ZonePreset(
                        name="Main Gate Line",
                        preset_type="line",
                        geometry_json={"points": [[0.50, 0.08], [0.50, 0.92]]},
                        color="#38bdf8",
                        alert_threshold=0,
                        dwell_alert_sec=0.0,
                        direction_labels_json={"in": "EAST", "out": "WEST"},
                        is_active=True,
                    ),
                    ZonePreset(
                        name="Central Monitoring Zone",
                        preset_type="polygon",
                        geometry_json={"points": [[0.28, 0.22], [0.72, 0.22], [0.72, 0.78], [0.28, 0.78]]},
                        color="#a78bfa",
                        alert_threshold=4,
                        dwell_alert_sec=3.0,
                        direction_labels_json={"in": "ENTER", "out": "EXIT"},
                        is_active=True,
                    ),
                ]
            )


def get_engine() -> Engine:
    if _engine is None:
        return init_db()
    return _engine


def get_session_factory() -> sessionmaker[Session]:
    if _SessionLocal is None:
        init_db()
    assert _SessionLocal is not None
    return _SessionLocal


def get_db_info() -> Dict[str, Any]:
    return {
        "backend": _active_backend,
        "url": _active_url_masked,
        "allow_sqlite_fallback": get_config().allow_sqlite_fallback,
        "initialized": _engine is not None,
    }


def get_db() -> Generator[Session, None, None]:
    """Plain generator dependency for FastAPI Depends(get_db) — NOT @contextmanager."""
    db = get_session_factory()()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


@contextmanager
def get_db_session() -> Iterator[Session]:
    """Context-managed session helper for background threads, scripts, and CLI tasks."""
    db = get_session_factory()()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
