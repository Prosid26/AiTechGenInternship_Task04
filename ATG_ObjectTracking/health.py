"""Standalone lightweight health check helper for FastAPI and monitoring."""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, Optional

SERVICE_NAME = "atg-object-tracking"
_START_TIME = time.monotonic()


def build_health_payload(
    model_loaded_fn: Optional[Callable[[], bool]] = None,
    service_name: str = SERVICE_NAME,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Return a minimal, non-blocking health payload safe for instant /health probes."""
    model_loaded = False
    if model_loaded_fn is not None:
        try:
            model_loaded = bool(model_loaded_fn())
        except Exception:
            model_loaded = False

    payload: Dict[str, Any] = {
        "status": "ok",
        "service": service_name,
        "model_loaded": model_loaded,
        "uptime_sec": round(max(0.0, time.monotonic() - _START_TIME), 2),
    }
    if extra:
        payload.update(extra)
    return payload


def register_fastapi_health(
    app: Any,
    model_loaded_fn: Optional[Callable[[], bool]] = None,
    service_name: str = SERVICE_NAME,
    path: str = "/health",
) -> None:
    """Register an instant, zero-blocking GET /health endpoint on a FastAPI app."""

    @app.get(path, tags=["health"], include_in_schema=True)
    def health_check() -> Dict[str, Any]:
        return build_health_payload(
            model_loaded_fn=model_loaded_fn,
            service_name=service_name,
        )
