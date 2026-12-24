"""Central environment and backend configuration for ATG_ObjectTracking."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=False)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _resolve_dir(raw_value: str, default_name: str) -> Path:
    value = (raw_value or default_name).strip()
    path = Path(value)
    if not path.is_absolute():
        path = BASE_DIR / path
    return path.resolve()


@dataclass(frozen=True)
class AppConfig:
    """Immutable application settings loaded from environment variables."""

    app_name: str = "ATG_ObjectTracking"
    service_name: str = "atg-object-tracking"
    app_env: str = field(default_factory=lambda: os.getenv("APP_ENV", "development").strip())
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO").strip().upper())
    python_version_target: str = field(
        default_factory=lambda: os.getenv("PYTHON_VERSION", "3.12.8").strip()
    )
    host: str = field(default_factory=lambda: os.getenv("HOST", "127.0.0.1").strip())
    port: int = field(default_factory=lambda: int(os.getenv("PORT", "8500")))
    backend_url: str = field(
        default_factory=lambda: os.getenv("BACKEND_URL", "http://127.0.0.1:8500").rstrip("/")
    )
    database_url: str = field(default_factory=lambda: os.getenv("DATABASE_URL", "").strip())
    allow_sqlite_fallback: bool = field(
        default_factory=lambda: _env_bool("VISION_ALLOW_SQLITE_FALLBACK", True)
    )
    data_dir: Path = field(default_factory=lambda: _resolve_dir(os.getenv("DATA_DIR", "data"), "data"))
    model_dir: Path = field(
        default_factory=lambda: _resolve_dir(os.getenv("MODEL_DIR", "models"), "models")
    )
    default_model: str = field(
        default_factory=lambda: os.getenv("DEFAULT_MODEL", "yolo11n.pt").strip()
    )
    default_tracker: str = field(
        default_factory=lambda: os.getenv("DEFAULT_TRACKER", "bytetrack").strip().lower()
    )
    conf_threshold: float = field(
        default_factory=lambda: float(os.getenv("CONF_THRESHOLD", "0.35"))
    )
    iou_threshold: float = field(
        default_factory=lambda: float(os.getenv("IOU_THRESHOLD", "0.45"))
    )
    default_imgsz: int = field(default_factory=lambda: int(os.getenv("DEFAULT_IMGSZ", "416")))
    omp_num_threads: int = field(
        default_factory=lambda: max(1, int(os.getenv("OMP_NUM_THREADS", "1")))
    )
    cors_origins_raw: str = field(default_factory=lambda: os.getenv("CORS_ORIGINS", "*").strip())

    @property
    def is_production(self) -> bool:
        return self.app_env.lower() in {"prod", "production"}

    @property
    def is_render(self) -> bool:
        return bool(os.getenv("RENDER") or os.getenv("RENDER_SERVICE_ID"))

    @property
    def sessions_dir(self) -> Path:
        return self.data_dir / "sessions"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def exports_dir(self) -> Path:
        return self.data_dir / "exports"

    @property
    def sqlite_path(self) -> Path:
        return self.data_dir / "sightline.db"

    @property
    def cors_origins(self) -> List[str]:
        if not self.cors_origins_raw or self.cors_origins_raw == "*":
            return ["*"]
        return [item.strip() for item in self.cors_origins_raw.split(",") if item.strip()]

    def ensure_dirs(self) -> None:
        for path in (
            self.data_dir,
            self.model_dir,
            self.sessions_dir,
            self.uploads_dir,
            self.exports_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


def get_config() -> AppConfig:
    """Build a fresh config reflecting current environment variables."""
    return AppConfig()


def apply_thread_caps(num_threads: int | None = None) -> int:
    """Apply conservative CPU thread limits suitable for laptops and Render free tier."""
    cap = max(1, int(num_threads or get_config().omp_num_threads))
    cap_str = str(cap)
    for var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ.setdefault(var, cap_str)
    return cap


config = get_config()
