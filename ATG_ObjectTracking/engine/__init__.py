"""ATG_ObjectTracking core computer vision engine."""

from engine.analytics import AnalyticsEngine, LineDefinition, ZoneDefinition
from engine.exports import export_csv, export_json, export_markdown, save_exports
from engine.models import MODEL_CATALOG, ModelManager, detect_hardware_profile
from engine.pipeline import (
    SessionManager,
    VisionPipeline,
    generate_synthetic_demo_video,
    open_rtsp_capture,
)
from engine.tracker import (
    BaseTracker,
    BoTSORTTracker,
    ByteTracker,
    Detection,
    TrackState,
    create_tracker,
)

__all__ = [
    "MODEL_CATALOG",
    "ModelManager",
    "detect_hardware_profile",
    "Detection",
    "TrackState",
    "BaseTracker",
    "ByteTracker",
    "BoTSORTTracker",
    "create_tracker",
    "LineDefinition",
    "ZoneDefinition",
    "AnalyticsEngine",
    "VisionPipeline",
    "SessionManager",
    "generate_synthetic_demo_video",
    "open_rtsp_capture",
    "export_csv",
    "export_json",
    "export_markdown",
    "save_exports",
]
