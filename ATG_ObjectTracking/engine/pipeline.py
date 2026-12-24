"""Unified VisionPipeline, media I/O, synthetic demo video generator, and SessionManager."""

from __future__ import annotations

import base64
import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from backend_config import get_config
from db import AnalyticsEvent, DetectionSession, get_db_session
from engine.analytics import AnalyticsEngine, LineDefinition, ZoneDefinition
from engine.models import ModelManager
from engine.tracker import BaseTracker, TrackState, create_tracker

logger = logging.getLogger(__name__)

# Distinct high-contrast BGR colors for track ID overlays
_TRACK_PALETTE: List[Tuple[int, int, int]] = [
    (248, 189, 56),   # Sky Cyan
    (129, 185, 16),   # Emerald
    (250, 139, 167),  # Violet
    (36, 191, 251),   # Amber
    (113, 113, 248),  # Rose
    (212, 182, 6),    # Teal
    (244, 114, 182),  # Pink
    (94, 197, 34),    # Green
]


def _color_for_id(track_id: int) -> Tuple[int, int, int]:
    return _TRACK_PALETTE[(track_id - 1) % len(_TRACK_PALETTE)]


def decode_image_bytes(raw_bytes: bytes) -> np.ndarray:
    """Decode JPEG/PNG/WebP bytes into a BGR NumPy frame."""
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Unable to decode image payload.")
    return frame


def decode_base64_image(data_uri_or_b64: str) -> np.ndarray:
    """Decode base64 string (with or without data:image/...;base64, prefix) to BGR frame."""
    payload = data_uri_or_b64.strip()
    if "," in payload and payload.startswith("data:"):
        payload = payload.split(",", 1)[1]
    raw = base64.b64decode(payload)
    return decode_image_bytes(raw)


def encode_jpeg_base64(frame: np.ndarray, quality: int = 80) -> str:
    """Encode a BGR frame to a base64 JPEG data string."""
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("Failed to encode JPEG frame.")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def open_rtsp_capture(rtsp_url: str, buffer_size: int = 1) -> cv2.VideoCapture:
    """Helper to open an RTSP camera stream with low-latency buffering."""
    cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
    if hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
        cap.set(cv2.CAP_PROP_BUFFERSIZE, buffer_size)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open RTSP stream: {rtsp_url}")
    return cap


def generate_synthetic_demo_video(
    output_path: Path | str,
    width: int = 640,
    height: int = 360,
    fps: float = 15.0,
    num_frames: int = 90,
) -> Path:
    """Generate a crisp dark-studio synthetic video with moving objects crossing lines & zones.

    Colors match SyntheticObjectDetector HSV bands so offline demos, test_core.py, and pytest
    produce repeatable multi-object tracks, line crossings, zone dwells, speed stats, and heatmaps.
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out), fourcc, float(fps), (int(width), int(height)))
    if not writer.isOpened():
        raise RuntimeError(f"Unable to open VideoWriter for {out}")

    # (label, BGR color, x0, y0, vx_per_frame, vy_per_frame, w, h, start_frame, end_frame)
    actors = [
        ("CAR", (235, 165, 30), -60.0, 95.0, 8.8, 0.25, 72, 38, 0, num_frames),         # Blue/Cyan -> car
        ("PERSON", (70, 210, 65), 670.0, 185.0, -7.2, -0.15, 34, 62, 4, num_frames),   # Green -> person
        ("TRUCK", (35, 145, 245), -85.0, 245.0, 6.9, -0.35, 90, 48, 8, num_frames),    # Orange -> truck
        ("BIKE", (220, 75, 195), 255.0, -50.0, 2.8, 5.2, 42, 42, 12, num_frames),      # Violet -> bicycle
        ("PERSON", (75, 225, 80), 210.0, 155.0, 3.6, 0.2, 36, 60, 0, num_frames),      # Dwelling person
    ]

    try:
        for i in range(int(num_frames)):
            frame = np.full((height, width, 3), (20, 18, 16), dtype=np.uint8)
            # Subtle perspective lane grid
            for gx in range(0, width, 64):
                cv2.line(frame, (gx, 0), (gx, height), (34, 31, 28), 1)
            for gy in range(0, height, 60):
                cv2.line(frame, (0, gy), (width, gy), (34, 31, 28), 1)
            # Roadway bands
            cv2.line(frame, (0, height // 2), (width, height // 2), (55, 58, 66), 2)

            for _, bgr, x0, y0, vx, vy, aw, ah, s_idx, e_idx in actors:
                if i < s_idx or i >= e_idx:
                    continue
                t = i - s_idx
                x = int(round(x0 + vx * t))
                y = int(round(y0 + vy * t))
                if x + aw < -10 or x > width + 10 or y + ah < -10 or y > height + 10:
                    continue
                x1, y1 = max(0, x), max(0, y)
                x2, y2 = min(width, x + aw), min(height, y + ah)
                if x2 - x1 < 8 or y2 - y1 < 8:
                    continue
                cv2.rectangle(frame, (x1, y1), (x2, y2), bgr, -1)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (240, 240, 240), 1)

            cv2.putText(
                frame,
                f"ATG SYNTHETIC DEMO  F{i + 1:03d}/{num_frames:03d}",
                (14, height - 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (155, 165, 180),
                1,
                cv2.LINE_AA,
            )
            writer.write(frame)
    finally:
        writer.release()

    return out


class VisionPipeline:
    """End-to-end detect -> track -> analytics -> annotate pipeline for one session."""

    def __init__(
        self,
        model_manager: Optional[ModelManager] = None,
        model_name: Optional[str] = None,
        tracker_type: str = "bytetrack",
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        imgsz: int = 416,
        class_filter: Optional[Sequence[str]] = None,
        pixels_per_meter: float = 18.0,
        detector_backend: str = "auto",
        presets: Optional[Sequence[Dict[str, Any]]] = None,
        crowd_alert_threshold: int = 6,
    ) -> None:
        cfg = get_config()
        self.model_manager = model_manager or ModelManager()
        self.model_name = model_name or cfg.default_model
        self.tracker_type = (tracker_type or cfg.default_tracker).lower()
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.imgsz = int(imgsz)
        self.class_filter = list(class_filter) if class_filter else None
        self.pixels_per_meter = float(pixels_per_meter)
        self.detector_backend = detector_backend

        self.tracker: BaseTracker = create_tracker(
            tracker_type=self.tracker_type,
            conf_threshold=self.conf_threshold,
            iou_threshold=self.iou_threshold,
        )
        self.analytics = AnalyticsEngine(
            pixels_per_meter=self.pixels_per_meter,
            crowd_alert_threshold=crowd_alert_threshold,
        )
        if presets is not None:
            self.analytics.configure_presets(presets, pixels_per_meter=self.pixels_per_meter)

        self._frame_index = 0
        self._last_frame_ms: List[float] = []
        self._last_frame_bgr: Optional[np.ndarray] = None

    def reset(self) -> None:
        self.tracker.reset()
        self.analytics.reset()
        self._frame_index = 0
        self._last_frame_ms.clear()
        self._last_frame_bgr = None

    def _draw_tracks(
        self,
        frame: np.ndarray,
        tracks: Sequence[TrackState],
        track_speeds: Dict[str, Dict[str, float]],
    ) -> None:
        for trk in tracks:
            color = _color_for_id(trk.track_id)
            box = trk.bbox
            x1, y1, x2, y2 = int(round(box[0])), int(round(box[1])), int(round(box[2])), int(round(box[3]))

            # Segmentation mask contour if provided by -seg models
            if trk.mask_polygon and len(trk.mask_polygon) >= 3:
                pts = np.array([[int(p[0]), int(p[1])] for p in trk.mask_polygon], dtype=np.int32)
                overlay = frame.copy()
                cv2.fillPoly(overlay, [pts], color)
                cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, dst=frame)
                cv2.polylines(frame, [pts], True, color, 1, cv2.LINE_AA)

            # Trail polyline
            if len(trk.trail) >= 2:
                trail_pts = np.array([[int(px), int(py)] for px, py in trk.trail], dtype=np.int32)
                cv2.polylines(frame, [trail_pts], False, color, 2, cv2.LINE_AA)

            # Corner-accented bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)

            speed_info = track_speeds.get(str(trk.track_id), {})
            kmh = speed_info.get("estimated_kmh", 0.0)
            label = f"#{trk.track_id} {trk.class_name} {trk.score:.2f}"
            if kmh >= 0.5:
                label += f" {kmh:.1f}km/h"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            ly = max(th + 6, y1)
            cv2.rectangle(frame, (x1, ly - th - 6), (x1 + tw + 8, ly), color, -1)
            cv2.putText(
                frame,
                label,
                (x1 + 4, ly - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (12, 12, 12),
                1,
                cv2.LINE_AA,
            )

    def _draw_hud(self, frame: np.ndarray, fps: float, snapshot: Dict[str, Any], backend_used: str) -> None:
        text = (
            f"{self.tracker_type.upper()} | {backend_used} | "
            f"Active:{snapshot['active_tracks']} Unique:{snapshot['unique_tracks']} | "
            f"Density:{snapshot['crowd_density_level'].upper()} | {fps:.1f} FPS"
        )
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 26), (12, 13, 18), -1)
        cv2.putText(
            frame,
            text,
            (10, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (226, 232, 240),
            1,
            cv2.LINE_AA,
        )

    def process_frame(
        self,
        frame: np.ndarray,
        timestamp_sec: Optional[float] = None,
        fps_hint: float = 15.0,
        annotate: bool = True,
    ) -> Dict[str, Any]:
        """Process a single BGR frame through detection, tracking, analytics, and rendering."""
        t0 = time.perf_counter()
        self._frame_index += 1
        h, w = frame.shape[:2]
        ts = float(timestamp_sec) if timestamp_sec is not None else (self._frame_index / max(1.0, fps_hint))

        pred = self.model_manager.predict(
            frame=frame,
            model_name=self.model_name,
            conf_threshold=self.conf_threshold,
            iou_threshold=self.iou_threshold,
            imgsz=self.imgsz,
            class_filter=self.class_filter,
            backend=self.detector_backend,
        )

        tracks = self.tracker.update(
            detections=pred["detections"],
            frame=frame,
            frame_index=self._frame_index,
            timestamp_sec=ts,
        )
        removed = getattr(self.tracker, "last_removed_tracks", [])

        snapshot = self.analytics.update(
            tracks=tracks,
            removed_tracks=removed,
            frame_index=self._frame_index,
            timestamp_sec=ts,
            frame_width=w,
            frame_height=h,
            fps=fps_hint,
        )

        annotated = frame.copy() if annotate else frame
        if annotate:
            self.analytics.draw_overlays(annotated)
            if pred.get("classification") and pred["classification"].get("top1"):
                top1 = pred["classification"]["top1"]
                cv2.putText(
                    annotated,
                    f"Scene: {top1['class_name']} ({top1['score']:.2f})",
                    (12, 52),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (56, 189, 248),
                    2,
                    cv2.LINE_AA,
                )
            self._draw_tracks(annotated, tracks, snapshot["track_speeds"])

        proc_ms = (time.perf_counter() - t0) * 1000.0
        self._last_frame_ms.append(proc_ms)
        if len(self._last_frame_ms) > 60:
            self._last_frame_ms = self._last_frame_ms[-60:]
        eff_fps = 1000.0 / max(1e-3, float(np.mean(self._last_frame_ms)))

        if annotate:
            self._draw_hud(annotated, eff_fps, snapshot, pred["backend"])
        self._last_frame_bgr = frame if self._last_frame_bgr is None else self._last_frame_bgr

        return {
            "frame_index": self._frame_index,
            "timestamp_sec": round(ts, 3),
            "processing_ms": round(proc_ms, 2),
            "fps": round(eff_fps, 2),
            "backend": pred["backend"],
            "task": pred["task"],
            "warning": pred.get("warning"),
            "classification": pred.get("classification"),
            "tracks": [t.to_dict() for t in tracks],
            "analytics": snapshot,
            "annotated_frame": annotated if annotate else None,
        }

    def process_video(
        self,
        input_path: Path | str,
        output_video_path: Optional[Path | str] = None,
        output_heatmap_path: Optional[Path | str] = None,
        max_frames: Optional[int] = None,
        frame_skip: int = 1,
        should_stop: Optional[Callable[[], bool]] = None,
        wait_if_paused: Optional[Callable[[], None]] = None,
        progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        """Stream-process a video file frame-by-frame without buffering decoded video in RAM."""
        in_path = Path(input_path)
        if not in_path.exists():
            raise FileNotFoundError(f"Video file not found: {in_path}")

        cap = cv2.VideoCapture(str(in_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video file: {in_path}")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 360
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 15.0
        if not np.isfinite(fps) or fps <= 1.0 or fps > 120.0:
            fps = 15.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        frame_skip = max(1, int(frame_skip))

        writer: Optional[cv2.VideoWriter] = None
        out_vid_str: Optional[str] = None
        if output_video_path is not None:
            out_vid = Path(output_video_path)
            out_vid.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(out_vid), fourcc, fps / frame_skip, (width, height))
            if writer.isOpened():
                out_vid_str = str(out_vid)
            else:
                writer.release()
                writer = None

        latencies: List[float] = []
        processed = 0
        raw_idx = 0
        stopped = False
        first_frame: Optional[np.ndarray] = None
        last_backend = self.detector_backend

        try:
            while True:
                if should_stop and should_stop():
                    stopped = True
                    break
                if wait_if_paused:
                    wait_if_paused()
                    if should_stop and should_stop():
                        stopped = True
                        break

                ok, frame = cap.read()
                if not ok:
                    break
                raw_idx += 1
                if (raw_idx - 1) % frame_skip != 0:
                    continue
                if max_frames and processed >= max_frames:
                    break

                if first_frame is None:
                    first_frame = frame.copy()

                ts = (raw_idx - 1) / fps
                res = self.process_frame(frame, timestamp_sec=ts, fps_hint=fps, annotate=(writer is not None))
                processed += 1
                latencies.append(float(res["processing_ms"]))
                last_backend = res["backend"]

                if writer is not None and res["annotated_frame"] is not None:
                    writer.write(res["annotated_frame"])

                if progress_cb and (processed % 5 == 0 or processed == 1 or raw_idx >= total_frames):
                    progress_cb(
                        {
                            "processed_frames": processed,
                            "total_frames": max(total_frames // frame_skip, processed),
                            "frame_width": width,
                            "frame_height": height,
                            "fps": fps,
                            "avg_processing_ms": float(np.mean(latencies)),
                            "unique_tracks": res["analytics"]["unique_tracks"],
                            "total_detections": self.analytics.get_summary()["total_detections"],
                            "backend": last_backend,
                        }
                    )
        finally:
            cap.release()
            if writer is not None:
                writer.release()

        out_heat_str: Optional[str] = None
        if output_heatmap_path is not None:
            heat_path = Path(output_heatmap_path)
            heat_path.parent.mkdir(parents=True, exist_ok=True)
            heat_img = self.analytics.render_heatmap_image(width=width, height=height, background=first_frame)
            cv2.imwrite(str(heat_path), heat_img)
            out_heat_str = str(heat_path)

        summary = self.analytics.get_summary()
        summary["detector_backend"] = last_backend
        avg_ms = float(np.mean(latencies)) if latencies else 0.0

        return {
            "status": "stopped" if stopped else "completed",
            "frame_width": width,
            "frame_height": height,
            "fps": round(fps, 2),
            "total_frames": max(total_frames // frame_skip, processed),
            "processed_frames": processed,
            "avg_processing_ms": round(avg_ms, 2),
            "video_path": out_vid_str,
            "heatmap_path": out_heat_str,
            "summary": summary,
            "events": self.analytics.get_events(),
        }

    def process_images(self, frames: Sequence[np.ndarray]) -> List[Dict[str, Any]]:
        """Process a single image or batch of BGR frames through the pipeline."""
        return [self.process_frame(frame, annotate=True) for frame in frames]


@dataclass
class _ManagedSession:
    session_id: str
    pipeline: VisionPipeline
    stop_event: threading.Event = field(default_factory=threading.Event)
    pause_event: threading.Event = field(default_factory=threading.Event)
    thread: Optional[threading.Thread] = None
    state: str = "running"
    progress: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None


class SessionManager:
    """Thread-safe manager for live frame pipelines and background video processing jobs."""

    def __init__(self, model_manager: Optional[ModelManager] = None) -> None:
        self.model_manager = model_manager or ModelManager()
        self._lock = threading.Lock()
        self._jobs: Dict[str, _ManagedSession] = {}
        self._live_pipelines: Dict[str, VisionPipeline] = {}

    def get_or_create_live_pipeline(
        self,
        session_id: str,
        model_name: str,
        tracker_type: str,
        conf_threshold: float,
        iou_threshold: float,
        imgsz: int,
        class_filter: Optional[Sequence[str]] = None,
        pixels_per_meter: float = 18.0,
        detector_backend: str = "auto",
        presets: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> VisionPipeline:
        with self._lock:
            existing = self._live_pipelines.get(session_id)
            if existing is not None:
                if existing.model_name == model_name and existing.tracker_type == tracker_type:
                    existing.conf_threshold = conf_threshold
                    existing.iou_threshold = iou_threshold
                    existing.imgsz = imgsz
                    existing.class_filter = list(class_filter) if class_filter else None
                    existing.pixels_per_meter = pixels_per_meter
                    existing.analytics.pixels_per_meter = max(0.1, pixels_per_meter)
                    existing.detector_backend = detector_backend
                    return existing
            pipeline = VisionPipeline(
                model_manager=self.model_manager,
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
            self._live_pipelines[session_id] = pipeline
            return pipeline

    def get_live_pipeline(self, session_id: str) -> Optional[VisionPipeline]:
        with self._lock:
            return self._live_pipelines.get(session_id)

    def get_active_pipeline(self, session_id: str) -> Optional[VisionPipeline]:
        with self._lock:
            if session_id in self._jobs:
                return self._jobs[session_id].pipeline
            return self._live_pipelines.get(session_id)

    def start_video_session(
        self,
        session_id: str,
        input_path: Path | str,
        model_name: str,
        tracker_type: str = "bytetrack",
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        imgsz: int = 416,
        class_filter: Optional[Sequence[str]] = None,
        pixels_per_meter: float = 18.0,
        detector_backend: str = "auto",
        presets: Optional[Sequence[Dict[str, Any]]] = None,
        max_frames: Optional[int] = None,
        frame_skip: int = 1,
        crowd_alert_threshold: int = 6,
    ) -> str:
        cfg = get_config()
        cfg.ensure_dirs()
        sess_dir = cfg.sessions_dir / session_id
        sess_dir.mkdir(parents=True, exist_ok=True)
        out_video = sess_dir / "annotated.mp4"
        out_heatmap = sess_dir / "heatmap.png"

        pipeline = VisionPipeline(
            model_manager=self.model_manager,
            model_name=model_name,
            tracker_type=tracker_type,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
            imgsz=imgsz,
            class_filter=class_filter,
            pixels_per_meter=pixels_per_meter,
            detector_backend=detector_backend,
            presets=presets,
            crowd_alert_threshold=crowd_alert_threshold,
        )

        job = _ManagedSession(session_id=session_id, pipeline=pipeline, state="running")
        with self._lock:
            self._jobs[session_id] = job

        def _wait_if_paused() -> None:
            while job.pause_event.is_set() and not job.stop_event.is_set():
                time.sleep(0.1)

        def _on_progress(info: Dict[str, Any]) -> None:
            job.progress = info
            try:
                with get_db_session() as db:
                    row = db.get(DetectionSession, session_id)
                    if row is not None and row.status not in {"stopped", "completed", "failed"}:
                        row.processed_frames = int(info.get("processed_frames", 0))
                        row.total_frames = int(info.get("total_frames", 0))
                        row.frame_width = int(info.get("frame_width", 0))
                        row.frame_height = int(info.get("frame_height", 0))
                        row.fps = float(info.get("fps", 0.0))
                        row.avg_processing_ms = float(info.get("avg_processing_ms", 0.0))
                        row.unique_tracks = int(info.get("unique_tracks", 0))
                        row.total_detections = int(info.get("total_detections", 0))
                        row.status = "paused" if job.pause_event.is_set() else "running"
            except Exception as exc:
                logger.debug("Progress DB sync skipped for %s: %s", session_id, exc)

        def _runner() -> None:
            try:
                result = pipeline.process_video(
                    input_path=input_path,
                    output_video_path=out_video,
                    output_heatmap_path=out_heatmap,
                    max_frames=max_frames,
                    frame_skip=frame_skip,
                    should_stop=job.stop_event.is_set,
                    wait_if_paused=_wait_if_paused,
                    progress_cb=_on_progress,
                )
                job.state = result["status"]
                with get_db_session() as db:
                    row = db.get(DetectionSession, session_id)
                    if row is not None:
                        row.status = result["status"]
                        row.frame_width = result["frame_width"]
                        row.frame_height = result["frame_height"]
                        row.fps = result["fps"]
                        row.total_frames = result["total_frames"]
                        row.processed_frames = result["processed_frames"]
                        row.unique_tracks = result["summary"]["unique_tracks"]
                        row.total_detections = result["summary"]["total_detections"]
                        row.avg_processing_ms = result["avg_processing_ms"]
                        row.video_path = result["video_path"]
                        row.heatmap_path = result["heatmap_path"]
                        row.summary_json = result["summary"]
                        row.completed_at = datetime.now(timezone.utc)

                    # Persist key events (cap at 250 per video session for lean storage).
                    events = result.get("events", [])
                    prioritized = [e for e in events if e["event_type"] in {"alert", "line_crossing", "zone_enter", "zone_exit"}]
                    others = [e for e in events if e["event_type"] not in {"alert", "line_crossing", "zone_enter", "zone_exit"}]
                    to_store = (prioritized + others[: max(0, 250 - len(prioritized))])[:250]
                    for evt in to_store:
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
            except Exception as exc:
                logger.exception("Video session %s failed", session_id)
                job.state = "failed"
                job.error = str(exc)
                try:
                    with get_db_session() as db:
                        row = db.get(DetectionSession, session_id)
                        if row is not None:
                            row.status = "failed"
                            row.error_message = str(exc)
                except Exception:
                    pass

        thread = threading.Thread(target=_runner, name=f"vision-session-{session_id}", daemon=True)
        job.thread = thread
        thread.start()
        return session_id

    def control_session(self, session_id: str, action: str) -> Dict[str, Any]:
        """Control a live or background session: pause | resume | stop | reset."""
        cmd = (action or "").strip().lower()
        if cmd not in {"pause", "resume", "stop", "reset"}:
            raise ValueError(f"Unsupported control action: {action}")

        with self._lock:
            job = self._jobs.get(session_id)
            live = self._live_pipelines.get(session_id)

        if job is not None:
            if cmd == "pause":
                job.pause_event.set()
                job.state = "paused"
            elif cmd == "resume":
                job.pause_event.clear()
                if job.thread and job.thread.is_alive():
                    job.state = "running"
            elif cmd == "stop":
                job.pause_event.clear()
                job.stop_event.set()
                job.state = "stopped"
            elif cmd == "reset":
                job.pause_event.clear()
                job.pipeline.reset()
                job.progress = {}
            status = job.state
        elif live is not None:
            if cmd == "reset":
                live.reset()
                status = "reset"
            elif cmd == "stop":
                with self._lock:
                    self._live_pipelines.pop(session_id, None)
                status = "stopped"
            elif cmd == "pause":
                status = "paused"
            else:
                status = "running"
        else:
            status = cmd

        with get_db_session() as db:
            row = db.get(DetectionSession, session_id)
            if row is not None and cmd in {"pause", "resume", "stop", "reset"}:
                if cmd == "pause":
                    row.status = "paused"
                elif cmd == "resume" and row.status == "paused":
                    row.status = "running"
                elif cmd == "stop":
                    row.status = "stopped"
                elif cmd == "reset":
                    row.processed_frames = 0
                    row.unique_tracks = 0
                    row.total_detections = 0
                    row.summary_json = {}
                    if row.status not in {"running"}:
                        row.status = "created"

        return {"session_id": session_id, "action": cmd, "status": status}

    def remove_session(self, session_id: str) -> None:
        with self._lock:
            job = self._jobs.pop(session_id, None)
            self._live_pipelines.pop(session_id, None)
        if job is not None:
            job.pause_event.clear()
            job.stop_event.set()
            if job.thread and job.thread.is_alive():
                job.thread.join(timeout=2.0)


def new_session_id() -> str:
    return uuid.uuid4().hex[:12]
