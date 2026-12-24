"""FastAPI REST & WebSocket server for ATG_ObjectTracking (Sightline / odt edition)."""

from __future__ import annotations

import logging
import shutil
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional

import cv2
from fastapi import (
    Depends,
    FastAPI,
    HTTPException,
    Query,
    Request,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, Response
from pydantic import BaseModel, Field
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from backend_config import apply_thread_caps, get_config
from db import (
    AnalyticsEvent,
    DetectionSession,
    ModelConfig,
    ZonePreset,
    get_db,
    get_db_info,
    get_db_session,
    init_db,
)
from engine.exports import export_csv, export_json, export_markdown
from engine.models import COMMON_CLASSES, ModelManager, detect_hardware_profile
from engine.pipeline import (
    SessionManager,
    decode_base64_image,
    decode_image_bytes,
    encode_jpeg_base64,
    generate_synthetic_demo_video,
    new_session_id,
)
from health import register_fastapi_health

cfg = get_config()
apply_thread_caps(cfg.omp_num_threads)

logging.basicConfig(
    level=getattr(logging, cfg.log_level, logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("atg.server")

WEB_DIR = Path(__file__).resolve().parent / "web"
INDEX_HTML = WEB_DIR / "index.html"

model_manager = ModelManager(model_dir=cfg.model_dir)
session_manager = SessionManager(model_manager=model_manager)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Non-blocking startup: only ensure folders and DB schema; never load ML weights here."""
    cfg_now = get_config()
    cfg_now.ensure_dirs()
    init_db(seed_defaults=True)
    logger.info("ATG_ObjectTracking server ready (model lazy-loading enabled).")
    yield
    logger.info("ATG_ObjectTracking server shutting down.")


app = FastAPI(
    title="ATG_ObjectTracking API",
    description="Modular AI Vision & Object-Tracking Platform (YOLO11/YOLOv8 + ByteTrack/BoT-SORT)",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=cfg.cors_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register instant GET /health endpoint before heavy routes.
register_fastapi_health(
    app,
    model_loaded_fn=model_manager.is_model_loaded,
    service_name=cfg.service_name,
)


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------


class BenchmarkRequest(BaseModel):
    model_config = {"protected_namespaces": ()}

    model_name: str = Field(default="yolo11n.pt")
    imgsz: int = Field(default=416, ge=128, le=1280)
    iterations: int = Field(default=3, ge=1, le=10)
    backend: str = Field(default="auto")


class SessionControlRequest(BaseModel):
    action: str = Field(..., description="pause | resume | stop | reset")


class ZonePresetCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=128)
    preset_type: str = Field(default="polygon", description="polygon | line")
    geometry: Dict[str, Any] = Field(
        default_factory=lambda: {"points": [[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]]}
    )
    color: str = Field(default="#38bdf8", max_length=16)
    alert_threshold: int = Field(default=0, ge=0, le=500)
    dwell_alert_sec: float = Field(default=0.0, ge=0.0, le=3600.0)
    direction_labels: Dict[str, str] = Field(default_factory=lambda: {"in": "IN", "out": "OUT"})
    is_active: bool = Field(default=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _load_active_presets(db: Session) -> List[Dict[str, Any]]:
    rows = db.execute(select(ZonePreset).where(ZonePreset.is_active.is_(True))).scalars().all()
    return [row.to_dict() for row in rows]


def _parse_class_filter(raw: Any) -> Optional[List[str]]:
    if not raw:
        return None
    if isinstance(raw, list):
        items = [str(x).strip() for x in raw if str(x).strip()]
        return items or None
    if isinstance(raw, str):
        items = [part.strip() for part in raw.split(",") if part.strip()]
        return items or None
    return None


def _ensure_live_session_record(
    session_id: str,
    model_name: str,
    tracker_type: str,
    conf_threshold: float,
    iou_threshold: float,
    imgsz: int,
    pixels_per_meter: float,
) -> None:
    with get_db_session() as db:
        existing = db.get(DetectionSession, session_id)
        if existing is None:
            db.add(
                DetectionSession(
                    id=session_id,
                    name=f"Live Vision ({session_id[:6]})",
                    source_type="webcam",
                    source_name="browser-webcam",
                    model_name=model_name,
                    task_type="segment" if "-seg" in model_name else ("classify" if "-cls" in model_name else "detect"),
                    tracker_type=tracker_type,
                    status="running",
                    conf_threshold=conf_threshold,
                    iou_threshold=iou_threshold,
                    imgsz=imgsz,
                    pixels_per_meter=pixels_per_meter,
                )
            )


def _sync_live_session_summary(session_id: str, summary: Dict[str, Any], events: List[Dict[str, Any]]) -> None:
    with get_db_session() as db:
        row = db.get(DetectionSession, session_id)
        if row is not None:
            row.processed_frames = int(summary.get("frames_analyzed", 0))
            row.unique_tracks = int(summary.get("unique_tracks", 0))
            row.total_detections = int(summary.get("total_detections", 0))
            row.summary_json = summary
        for evt in events:
            if evt["event_type"] in {"alert", "line_crossing", "zone_enter", "zone_exit"}:
                db.add(
                    AnalyticsEvent(
                        session_id=session_id,
                        event_type=evt["event_type"],
                        severity=evt["severity"],
                        track_id=evt["track_id"],
                        class_name=evt["class_name"],
                        zone_name=evt["zone_name"],
                        direction=evt["direction"],
                        message=evt["message"],
                        frame_index=evt["frame_index"],
                        timestamp_sec=evt["timestamp_sec"],
                        metadata_json=evt["metadata"],
                    )
                )


def _process_live_frame(
    frame_bgr: Any,
    session_id: str,
    model_name: str,
    tracker_type: str,
    conf_threshold: float,
    iou_threshold: float,
    imgsz: int,
    class_filter: Optional[List[str]],
    pixels_per_meter: float,
    detector_backend: str,
    return_image: bool = True,
) -> Dict[str, Any]:
    with get_db_session() as db:
        presets = _load_active_presets(db)

    _ensure_live_session_record(
        session_id=session_id,
        model_name=model_name,
        tracker_type=tracker_type,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
        imgsz=imgsz,
        pixels_per_meter=pixels_per_meter,
    )

    pipeline = session_manager.get_or_create_live_pipeline(
        session_id=session_id,
        model_name=model_name,
        tracker_type=tracker_type,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
        imgsz=imgsz,
        class_filter=class_filter,
        pixels_per_meter=pixels_per_meter,
        detector_backend=detector_backend,
        presets=presets,
    )

    res = pipeline.process_frame(frame_bgr, annotate=return_image)
    summary = pipeline.analytics.get_summary()
    new_events = res["analytics"].get("new_events", [])

    # Sync DB periodically or whenever a notable event occurs.
    if new_events or res["frame_index"] % 10 == 1:
        _sync_live_session_summary(session_id, summary, new_events)

    payload: Dict[str, Any] = {
        "session_id": session_id,
        "frame_index": res["frame_index"],
        "timestamp_sec": res["timestamp_sec"],
        "processing_ms": res["processing_ms"],
        "fps": res["fps"],
        "backend": res["backend"],
        "task": res["task"],
        "warning": res["warning"],
        "classification": res["classification"],
        "tracks": res["tracks"],
        "analytics": res["analytics"],
        "summary": summary,
    }
    if return_image and res["annotated_frame"] is not None:
        payload["annotated_image"] = "data:image/jpeg;base64," + encode_jpeg_base64(
            res["annotated_frame"], quality=78
        )
    return payload


# ---------------------------------------------------------------------------
# Web Workspace & Config Routes
# ---------------------------------------------------------------------------


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def serve_workspace() -> HTMLResponse:
    if not INDEX_HTML.exists():
        return HTMLResponse("<h1>ATG_ObjectTracking UI missing</h1>", status_code=500)
    return HTMLResponse(INDEX_HTML.read_text(encoding="utf-8"))


@app.get("/api/config")
def api_config(db: Session = Depends(get_db)) -> Dict[str, Any]:
    cfg_now = get_config()
    presets = _load_active_presets(db)
    saved_configs = [r.to_dict() for r in db.execute(select(ModelConfig)).scalars().all()]
    return {
        "app_name": cfg_now.app_name,
        "service": cfg_now.service_name,
        "app_env": cfg_now.app_env,
        "is_render": cfg_now.is_render,
        "default_model": cfg_now.default_model,
        "default_tracker": cfg_now.default_tracker,
        "conf_threshold": cfg_now.conf_threshold,
        "iou_threshold": cfg_now.iou_threshold,
        "default_imgsz": cfg_now.default_imgsz,
        "common_classes": COMMON_CLASSES,
        "model_loaded": model_manager.is_model_loaded(),
        "loaded_models": model_manager.loaded_models(),
        "database": get_db_info(),
        "active_zones": presets,
        "model_configs": saved_configs,
        "trackers": [
            {"id": "bytetrack", "label": "ByteTrack (Fast CPU, 2-stage Kalman + Hungarian)"},
            {"id": "botsort", "label": "BoT-SORT (ByteTrack + HSV Re-ID + GMC)"},
        ],
    }


@app.get("/api/hardware")
def api_hardware(check_torch: bool = Query(default=False)) -> Dict[str, Any]:
    return detect_hardware_profile(check_torch=check_torch)


@app.get("/api/models")
def api_models() -> Dict[str, Any]:
    return {
        "default_model": get_config().default_model,
        "loaded_models": model_manager.loaded_models(),
        "models": model_manager.list_catalog(),
    }


@app.post("/api/models/benchmark")
def api_models_benchmark(req: BenchmarkRequest, db: Session = Depends(get_db)) -> Dict[str, Any]:
    result = model_manager.benchmark_model(
        model_name=req.model_name,
        imgsz=req.imgsz,
        iterations=req.iterations,
        backend=req.backend,
    )
    # Record last benchmark time if a matching ModelConfig exists.
    matching = db.execute(select(ModelConfig).where(ModelConfig.model_file == req.model_name)).scalars().all()
    for row in matching:
        row.last_benchmark_ms = result["avg_ms"]
    return result


# ---------------------------------------------------------------------------
# Live Frame & WebSocket Tracking Routes
# ---------------------------------------------------------------------------


@app.post("/api/track/frame")
async def api_track_frame(request: Request) -> Dict[str, Any]:
    content_type = request.headers.get("content-type", "").lower()
    cfg_now = get_config()

    session_id = new_session_id()
    model_name = cfg_now.default_model
    tracker_type = cfg_now.default_tracker
    conf_threshold = cfg_now.conf_threshold
    iou_threshold = cfg_now.iou_threshold
    imgsz = cfg_now.default_imgsz
    pixels_per_meter = 18.0
    class_filter: Optional[List[str]] = None
    detector_backend = "auto"
    return_image = True

    try:
        if "multipart/form-data" in content_type:
            form = await request.form()
            file_obj = form.get("file") or form.get("image")
            if file_obj is None or not hasattr(file_obj, "read"):
                raise HTTPException(status_code=400, detail="Missing image file field ('file' or 'image').")
            raw = await file_obj.read()
            frame = decode_image_bytes(raw)
            session_id = str(form.get("session_id") or session_id)
            model_name = str(form.get("model_name") or model_name)
            tracker_type = str(form.get("tracker_type") or tracker_type)
            conf_threshold = float(form.get("conf_threshold") or conf_threshold)
            iou_threshold = float(form.get("iou_threshold") or iou_threshold)
            imgsz = int(form.get("imgsz") or imgsz)
            pixels_per_meter = float(form.get("pixels_per_meter") or pixels_per_meter)
            class_filter = _parse_class_filter(form.get("class_filter"))
            detector_backend = str(form.get("detector_backend") or detector_backend)
            return_image = str(form.get("return_image", "true")).lower() not in {"false", "0", "no"}
        else:
            body = await request.json()
            image_b64 = body.get("image") or body.get("frame")
            if not image_b64:
                raise HTTPException(status_code=400, detail="Missing base64 'image' field.")
            frame = decode_base64_image(str(image_b64))
            session_id = str(body.get("session_id") or session_id)
            model_name = str(body.get("model_name") or model_name)
            tracker_type = str(body.get("tracker_type") or tracker_type)
            conf_threshold = float(body.get("conf_threshold", conf_threshold))
            iou_threshold = float(body.get("iou_threshold", iou_threshold))
            imgsz = int(body.get("imgsz", imgsz))
            pixels_per_meter = float(body.get("pixels_per_meter", pixels_per_meter))
            class_filter = _parse_class_filter(body.get("class_filter"))
            detector_backend = str(body.get("detector_backend", detector_backend))
            return_image = bool(body.get("return_image", True))
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid frame request: {exc}") from exc

    return _process_live_frame(
        frame_bgr=frame,
        session_id=session_id,
        model_name=model_name,
        tracker_type=tracker_type,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
        imgsz=imgsz,
        class_filter=class_filter,
        pixels_per_meter=pixels_per_meter,
        detector_backend=detector_backend,
        return_image=return_image,
    )


@app.websocket("/ws/track")
async def websocket_track(ws: WebSocket) -> None:
    await ws.accept()
    cfg_now = get_config()
    try:
        while True:
            msg = await ws.receive_json()
            if msg.get("type") == "ping":
                await ws.send_json({"type": "pong"})
                continue
            image_b64 = msg.get("image") or msg.get("frame")
            if not image_b64:
                await ws.send_json({"error": "Missing 'image' base64 payload."})
                continue
            try:
                frame = decode_base64_image(str(image_b64))
                payload = _process_live_frame(
                    frame_bgr=frame,
                    session_id=str(msg.get("session_id") or "ws-live"),
                    model_name=str(msg.get("model_name") or cfg_now.default_model),
                    tracker_type=str(msg.get("tracker_type") or cfg_now.default_tracker),
                    conf_threshold=float(msg.get("conf_threshold", cfg_now.conf_threshold)),
                    iou_threshold=float(msg.get("iou_threshold", cfg_now.iou_threshold)),
                    imgsz=int(msg.get("imgsz", cfg_now.default_imgsz)),
                    class_filter=_parse_class_filter(msg.get("class_filter")),
                    pixels_per_meter=float(msg.get("pixels_per_meter", 18.0)),
                    detector_backend=str(msg.get("detector_backend", "auto")),
                    return_image=bool(msg.get("return_image", True)),
                )
                await ws.send_json(payload)
            except Exception as exc:
                await ws.send_json({"error": str(exc)})
    except WebSocketDisconnect:
        return
    except Exception as exc:
        logger.debug("WebSocket closed: %s", exc)


# ---------------------------------------------------------------------------
# Video Intelligence Routes
# ---------------------------------------------------------------------------


@app.post("/api/track/video")
async def api_track_video(request: Request) -> Dict[str, Any]:
    cfg_now = get_config()
    cfg_now.ensure_dirs()
    content_type = request.headers.get("content-type", "").lower()

    session_id = new_session_id()
    use_demo = False
    demo_frames = 90
    session_name = ""
    source_name = ""
    source_type = "video"
    model_name = cfg_now.default_model
    tracker_type = cfg_now.default_tracker
    conf_threshold = cfg_now.conf_threshold
    iou_threshold = cfg_now.iou_threshold
    imgsz = cfg_now.default_imgsz
    frame_skip = 1
    max_frames: Optional[int] = None
    pixels_per_meter = 18.0
    crowd_alert_threshold = 6
    class_filter: Optional[List[str]] = None
    detector_backend = "auto"
    upload_path: Optional[Path] = None

    if "multipart/form-data" in content_type:
        form = await request.form()
        use_demo = str(form.get("demo", "false")).lower() in {"1", "true", "yes"}
        model_name = str(form.get("model_name") or model_name)
        tracker_type = str(form.get("tracker_type") or tracker_type)
        conf_threshold = float(form.get("conf_threshold") or conf_threshold)
        iou_threshold = float(form.get("iou_threshold") or iou_threshold)
        imgsz = int(form.get("imgsz") or imgsz)
        frame_skip = max(1, int(form.get("frame_skip") or 1))
        if form.get("max_frames"):
            max_frames = max(1, int(form.get("max_frames")))
        pixels_per_meter = float(form.get("pixels_per_meter") or pixels_per_meter)
        crowd_alert_threshold = max(1, int(form.get("crowd_alert_threshold") or crowd_alert_threshold))
        class_filter = _parse_class_filter(form.get("class_filter"))
        detector_backend = str(form.get("detector_backend") or detector_backend)
        session_name = str(form.get("name") or "")
        demo_frames = max(15, min(300, int(form.get("demo_frames") or 90)))

        file_obj = form.get("file") or form.get("video")
        if file_obj is not None and hasattr(file_obj, "read") and not use_demo:
            orig_name = getattr(file_obj, "filename", "upload.mp4") or "upload.mp4"
            ext = Path(orig_name).suffix.lower()
            if ext not in {".mp4", ".avi", ".mov", ".mkv", ".webm"}:
                raise HTTPException(status_code=400, detail=f"Unsupported video format: {ext}")
            upload_path = cfg_now.uploads_dir / f"{session_id}{ext}"
            with upload_path.open("wb") as fh:
                shutil.copyfileobj(file_obj.file, fh)
            source_name = orig_name
        elif not use_demo:
            raise HTTPException(status_code=400, detail="Provide a video file upload or set demo=true.")
    else:
        try:
            body = await request.json()
        except Exception:
            body = {}
        use_demo = bool(body.get("demo", True))
        model_name = str(body.get("model_name") or model_name)
        tracker_type = str(body.get("tracker_type") or tracker_type)
        conf_threshold = float(body.get("conf_threshold", conf_threshold))
        iou_threshold = float(body.get("iou_threshold", iou_threshold))
        imgsz = int(body.get("imgsz", imgsz))
        frame_skip = max(1, int(body.get("frame_skip", 1)))
        if body.get("max_frames"):
            max_frames = max(1, int(body["max_frames"]))
        pixels_per_meter = float(body.get("pixels_per_meter", pixels_per_meter))
        crowd_alert_threshold = max(1, int(body.get("crowd_alert_threshold", crowd_alert_threshold)))
        class_filter = _parse_class_filter(body.get("class_filter"))
        detector_backend = str(body.get("detector_backend", detector_backend))
        session_name = str(body.get("name") or "")
        demo_frames = max(15, min(300, int(body.get("demo_frames", 90))))

    if use_demo:
        source_type = "synthetic_demo"
        source_name = f"synthetic_demo_{demo_frames}f.mp4"
        upload_path = cfg_now.uploads_dir / f"{session_id}_demo.mp4"
        generate_synthetic_demo_video(upload_path, num_frames=demo_frames)
        if detector_backend == "auto":
            detector_backend = "synthetic"
        if not session_name:
            session_name = f"Synthetic Demo ({tracker_type.upper()})"
    elif not session_name:
        session_name = f"Video: {source_name}"

    assert upload_path is not None
    task_type = "segment" if "-seg" in model_name else ("classify" if "-cls" in model_name else "detect")

    with get_db_session() as db:
        presets = _load_active_presets(db)
        db.add(
            DetectionSession(
                id=session_id,
                name=session_name,
                source_type=source_type,
                source_name=source_name,
                model_name=model_name,
                task_type=task_type,
                tracker_type=tracker_type,
                status="running",
                conf_threshold=conf_threshold,
                iou_threshold=iou_threshold,
                imgsz=imgsz,
                pixels_per_meter=pixels_per_meter,
            )
        )

    session_manager.start_video_session(
        session_id=session_id,
        input_path=upload_path,
        model_name=model_name,
        tracker_type=tracker_type,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
        imgsz=imgsz,
        class_filter=class_filter,
        pixels_per_meter=pixels_per_meter,
        detector_backend=detector_backend,
        presets=presets,
        max_frames=max_frames,
        frame_skip=frame_skip,
        crowd_alert_threshold=crowd_alert_threshold,
    )

    return {
        "session_id": session_id,
        "name": session_name,
        "source_type": source_type,
        "tracker_type": tracker_type,
        "model_name": model_name,
        "detector_backend": detector_backend,
        "status": "running",
    }


# ---------------------------------------------------------------------------
# Sessions, Control, Media & Export Routes
# ---------------------------------------------------------------------------


@app.post("/api/sessions/{session_id}/control")
def api_session_control(session_id: str, req: SessionControlRequest, db: Session = Depends(get_db)) -> Dict[str, Any]:
    row = db.get(DetectionSession, session_id)
    if row is None and session_manager.get_active_pipeline(session_id) is None:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    try:
        return session_manager.control_session(session_id, req.action)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/sessions")
def api_list_sessions(limit: int = Query(default=50, ge=1, le=200), db: Session = Depends(get_db)) -> Dict[str, Any]:
    rows = (
        db.execute(select(DetectionSession).order_by(desc(DetectionSession.created_at)).limit(limit))
        .scalars()
        .all()
    )
    return {"sessions": [row.to_dict(include_summary=False) for row in rows]}


@app.get("/api/sessions/{session_id}")
def api_get_session(session_id: str, db: Session = Depends(get_db)) -> Dict[str, Any]:
    row = db.get(DetectionSession, session_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    data = row.to_dict(include_summary=True)
    # Include live summary snapshot if still actively processing.
    pipeline = session_manager.get_active_pipeline(session_id)
    if pipeline is not None and row.status in {"running", "paused"}:
        data["summary"] = pipeline.analytics.get_summary()
    events = (
        db.execute(
            select(AnalyticsEvent)
            .where(AnalyticsEvent.session_id == session_id)
            .order_by(desc(AnalyticsEvent.id))
            .limit(100)
        )
        .scalars()
        .all()
    )
    data["events"] = [e.to_dict() for e in reversed(events)]
    return data


@app.delete("/api/sessions/{session_id}")
def api_delete_session(session_id: str, db: Session = Depends(get_db)) -> Dict[str, Any]:
    session_manager.remove_session(session_id)
    row = db.get(DetectionSession, session_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    db.delete(row)

    # Clean up generated session artifacts and demo uploads safely.
    cfg_now = get_config()
    sess_dir = cfg_now.sessions_dir / session_id
    if sess_dir.exists():
        shutil.rmtree(sess_dir, ignore_errors=True)
    for candidate in cfg_now.uploads_dir.glob(f"{session_id}*"):
        try:
            candidate.unlink()
        except OSError:
            pass
    return {"deleted": True, "session_id": session_id}


@app.get("/api/sessions/{session_id}/video")
def api_session_video(session_id: str, db: Session = Depends(get_db)) -> FileResponse:
    row = db.get(DetectionSession, session_id)
    if row is None or not row.video_path or not Path(row.video_path).exists():
        raise HTTPException(status_code=404, detail="Annotated video not available for this session.")
    return FileResponse(
        path=row.video_path,
        media_type="video/mp4",
        filename=f"{session_id}_annotated.mp4",
    )


@app.get("/api/sessions/{session_id}/heatmap")
def api_session_heatmap(
    session_id: str,
    format: str = Query(default="png"),
    db: Session = Depends(get_db),
) -> Response:
    row = db.get(DetectionSession, session_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")

    pipeline = session_manager.get_active_pipeline(session_id)
    want_json = format.lower() == "json"

    if want_json:
        if pipeline is not None:
            matrix = pipeline.analytics.get_heatmap_matrix()
            meta = pipeline.analytics.get_summary().get("heatmap_meta", {})
        else:
            matrix = []
            meta = (row.summary_json or {}).get("heatmap_meta", {})
        return JSONResponse({"session_id": session_id, "meta": meta, "matrix": matrix})

    if row.heatmap_path and Path(row.heatmap_path).exists():
        return FileResponse(
            path=row.heatmap_path,
            media_type="image/png",
            filename=f"{session_id}_heatmap.png",
        )

    if pipeline is not None:
        img = pipeline.analytics.render_heatmap_image()
        ok, buf = cv2.imencode(".png", img)
        if ok:
            return Response(content=buf.tobytes(), media_type="image/png")

    raise HTTPException(status_code=404, detail="Heatmap not available for this session yet.")


@app.get("/api/sessions/{session_id}/export")
def api_session_export(
    session_id: str,
    format: str = Query(default="json"),
    db: Session = Depends(get_db),
) -> Response:
    row = db.get(DetectionSession, session_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")

    meta = row.to_dict(include_summary=False)
    pipeline = session_manager.get_active_pipeline(session_id)
    summary = pipeline.analytics.get_summary() if (pipeline is not None and not row.summary_json) else (row.summary_json or {})
    events_rows = (
        db.execute(select(AnalyticsEvent).where(AnalyticsEvent.session_id == session_id).order_by(AnalyticsEvent.id))
        .scalars()
        .all()
    )
    events = [e.to_dict() for e in events_rows] if events_rows else summary.get("recent_events", [])

    fmt = format.strip().lower()
    if fmt == "csv":
        body = export_csv(meta, summary, events)
        return PlainTextResponse(
            content=body,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{session_id}_report.csv"'},
        )
    if fmt in {"md", "markdown"}:
        body = export_markdown(meta, summary, events)
        return PlainTextResponse(
            content=body,
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{session_id}_report.md"'},
        )
    if fmt == "json":
        body = export_json(meta, summary, events)
        return Response(
            content=body,
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="{session_id}_report.json"'},
        )
    raise HTTPException(status_code=400, detail="Unsupported export format. Use csv, json, or md.")


# ---------------------------------------------------------------------------
# Zone & Line Presets CRUD + Events Routes
# ---------------------------------------------------------------------------


@app.get("/api/zones")
def api_list_zones(db: Session = Depends(get_db)) -> Dict[str, Any]:
    rows = db.execute(select(ZonePreset).order_by(ZonePreset.id)).scalars().all()
    return {"zones": [r.to_dict() for r in rows]}


@app.post("/api/zones", status_code=201)
def api_create_zone(req: ZonePresetCreate, db: Session = Depends(get_db)) -> Dict[str, Any]:
    existing = db.execute(select(ZonePreset).where(ZonePreset.name == req.name)).scalar_one_or_none()
    if existing is not None:
        existing.preset_type = req.preset_type.lower()
        existing.geometry_json = req.geometry
        existing.color = req.color
        existing.alert_threshold = req.alert_threshold
        existing.dwell_alert_sec = req.dwell_alert_sec
        existing.direction_labels_json = req.direction_labels
        existing.is_active = req.is_active
        db.flush()
        return {"zone": existing.to_dict(), "updated": True}

    row = ZonePreset(
        name=req.name.strip(),
        preset_type="line" if req.preset_type.lower() == "line" else "polygon",
        geometry_json=req.geometry,
        color=req.color,
        alert_threshold=req.alert_threshold,
        dwell_alert_sec=req.dwell_alert_sec,
        direction_labels_json=req.direction_labels,
        is_active=req.is_active,
    )
    db.add(row)
    db.flush()
    return {"zone": row.to_dict(), "updated": False}


@app.delete("/api/zones/{zone_id}")
def api_delete_zone(zone_id: int, db: Session = Depends(get_db)) -> Dict[str, Any]:
    row = db.get(ZonePreset, zone_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"Zone preset {zone_id} not found.")
    db.delete(row)
    return {"deleted": True, "id": zone_id}


@app.get("/api/events")
def api_list_events(
    session_id: Optional[str] = Query(default=None),
    event_type: Optional[str] = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    stmt = select(AnalyticsEvent).order_by(desc(AnalyticsEvent.id)).limit(limit)
    if session_id:
        stmt = stmt.where(AnalyticsEvent.session_id == session_id)
    if event_type:
        stmt = stmt.where(AnalyticsEvent.event_type == event_type)
    rows = db.execute(stmt).scalars().all()
    return {"events": [r.to_dict() for r in rows]}
