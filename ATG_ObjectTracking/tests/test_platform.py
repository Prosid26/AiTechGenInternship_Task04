"""Comprehensive pytest suite for ATG_ObjectTracking."""

from __future__ import annotations

import base64
import json
import os
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

# Configure isolated test environment before importing app/db modules.
_TEST_TMP = tempfile.TemporaryDirectory(prefix="atg_ot_test_", ignore_cleanup_errors=True)
os.environ["DATA_DIR"] = str(Path(_TEST_TMP.name) / "data")
os.environ["MODEL_DIR"] = str(Path(_TEST_TMP.name) / "models")
os.environ["VISION_ALLOW_SQLITE_FALLBACK"] = "1"
os.environ["DATABASE_URL"] = ""

from db import (
    AnalyticsEvent,
    DetectionSession,
    ModelConfig,
    ZonePreset,
    get_db_session,
    init_db,
    normalize_database_url,
)
from engine.analytics import AnalyticsEngine, LineDefinition, ZoneDefinition
from engine.exports import export_csv, export_json, export_markdown
from engine.models import ModelManager, detect_hardware_profile
from engine.pipeline import VisionPipeline, generate_synthetic_demo_video
from engine.tracker import (
    BoTSORTTracker,
    ByteTracker,
    ConstantVelocityKalmanFilter,
    Detection,
    extract_appearance_embedding,
    iou_matrix,
    xyah_to_xyxy,
    xyxy_to_xyah,
)
import server


@pytest.fixture(autouse=True)
def _ensure_db() -> None:
    init_db(seed_defaults=True)


def _make_colored_frame(boxes: list[tuple[int, int, int, int, tuple[int, int, int]]]) -> np.ndarray:
    frame = np.full((360, 640, 3), (18, 18, 18), dtype=np.uint8)
    for x1, y1, x2, y2, bgr in boxes:
        cv2.rectangle(frame, (x1, y1), (x2, y2), bgr, -1)
    return frame


def test_tracker_box_and_iou_math() -> None:
    orig = np.array([100.0, 50.0, 200.0, 130.0])
    conv = xyah_to_xyxy(xyxy_to_xyah(orig))
    assert np.allclose(orig, conv, atol=1e-4)

    a = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=np.float64)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10]], dtype=np.float64)
    ious = iou_matrix(a, b)
    assert ious.shape == (2, 2)
    assert np.isclose(ious[0, 0], 1.0)
    assert np.isclose(ious[0, 1], 50.0 / 150.0, atol=1e-4)
    assert np.isclose(ious[1, 0], 0.0)


def test_kalman_filter_prediction_tracks_velocity() -> None:
    kf = ConstantVelocityKalmanFilter()
    mean, cov = kf.initiate(xyxy_to_xyah(np.array([10.0, 10.0, 50.0, 50.0])))
    for step in range(1, 6):
        mean, cov = kf.predict(mean, cov)
        meas = xyxy_to_xyah(np.array([10.0 + step * 5.0, 10.0, 50.0 + step * 5.0, 50.0]))
        mean, cov = kf.update(mean, cov, meas)
    assert mean[4] > 1.5  # positive x velocity estimated


def test_bytetrack_two_stage_low_conf_recovery() -> None:
    tracker = ByteTracker(track_thresh=0.5, low_thresh=0.1, match_thresh=0.8, track_buffer=10)
    t1 = tracker.update(
        [Detection(bbox=np.array([100, 100, 160, 180]), score=0.9, class_id=0, class_name="person")],
        frame_index=1,
        timestamp_sec=0.1,
    )
    assert len(t1) == 1
    tid = t1[0].track_id

    # Drop to low confidence on frame 2 -> Stage 2 should keep the same track ID alive.
    t2 = tracker.update(
        [Detection(bbox=np.array([104, 100, 164, 180]), score=0.22, class_id=0, class_name="person")],
        frame_index=2,
        timestamp_sec=0.2,
    )
    assert len(t2) == 1
    assert t2[0].track_id == tid


def test_botsort_appearance_reid_and_gmc() -> None:
    tracker = BoTSORTTracker(track_thresh=0.45, track_buffer=15, use_gmc=True)
    frame1 = _make_colored_frame([(80, 120, 150, 200, (230, 160, 30)), (350, 120, 420, 200, (50, 210, 60))])
    emb1 = extract_appearance_embedding(frame1, np.array([80, 120, 150, 200]))
    emb2 = extract_appearance_embedding(frame1, np.array([350, 120, 420, 200]))
    assert emb1 is not None and emb2 is not None
    assert float(np.dot(emb1, emb2)) < 0.5  # distinct colors yield low cosine similarity

    out1 = tracker.update(
        [
            {"bbox": [80, 120, 150, 200], "score": 0.9, "class_id": 2, "class_name": "car"},
            {"bbox": [350, 120, 420, 200], "score": 0.88, "class_id": 0, "class_name": "person"},
        ],
        frame=frame1,
        frame_index=1,
        timestamp_sec=0.0,
    )
    assert len(out1) == 2
    ids_initial = {t.track_id for t in out1}

    frame2 = _make_colored_frame([(90, 120, 160, 200, (230, 160, 30)), (342, 120, 412, 200, (50, 210, 60))])
    out2 = tracker.update(
        [
            {"bbox": [90, 120, 160, 200], "score": 0.9, "class_id": 2, "class_name": "car"},
            {"bbox": [342, 120, 412, 200], "score": 0.86, "class_id": 0, "class_name": "person"},
        ],
        frame=frame2,
        frame_index=2,
        timestamp_sec=0.1,
    )
    assert {t.track_id for t in out2} == ids_initial


def test_analytics_line_crossing_zone_dwell_speed_and_heatmap() -> None:
    analytics = AnalyticsEngine(
        lines=[LineDefinition(name="Gate", points=[[0.5, 0.0], [0.5, 1.0]], in_label="E", out_label="W")],
        zones=[ZoneDefinition(name="Box", points=[[0.3, 0.2], [0.7, 0.2], [0.7, 0.8], [0.3, 0.8]], alert_threshold=1, dwell_alert_sec=0.3)],
        pixels_per_meter=20.0,
        crowd_alert_threshold=1,
        frame_width=640,
        frame_height=360,
    )
    tracker = ByteTracker(track_thresh=0.3)

    # Object moves smoothly across x=320 (0.5 normalized) inside the polygon zone (overlapping IoU).
    xs = list(range(160, 491, 15))
    for idx, x in enumerate(xs):
        tracks = tracker.update(
            [{"bbox": [x - 30, 150, x + 30, 210], "score": 0.9, "class_id": 2, "class_name": "car"}],
            frame_index=idx + 1,
            timestamp_sec=idx * 0.1,
        )
        analytics.update(tracks, tracker.last_removed_tracks, idx + 1, idx * 0.1, 640, 360, fps=10.0)

    summary = analytics.get_summary()
    assert summary["unique_tracks"] == 1
    assert summary["line_counts"]["Gate"]["total"] >= 1
    assert summary["zones"]["Box"]["total_visits"] == 1
    assert summary["zones"]["Box"]["max_dwell_sec"] >= 0.4
    assert summary["alerts_count"] >= 1
    assert summary["tracks"][0]["avg_speed_px_s"] > 0
    assert summary["tracks"][0]["estimated_avg_kmh"] > 0
    matrix = analytics.get_heatmap_matrix()
    assert len(matrix) == analytics.heatmap_h
    assert max(max(row) for row in matrix) == pytest.approx(1.0, abs=0.01)

    heat_img = analytics.render_heatmap_image()
    assert heat_img.shape == (360, 640, 3)


def test_db_url_normalization_and_crud() -> None:
    assert normalize_database_url("postgres://u:p@host:5432/db") == "postgresql+psycopg://u:p@host:5432/db"
    assert normalize_database_url("postgresql://u:p@host:5432/db") == "postgresql+psycopg://u:p@host:5432/db"
    assert normalize_database_url("postgresql+psycopg://u:p@host/db") == "postgresql+psycopg://u:p@host/db"
    assert normalize_database_url("") == ""

    with get_db_session() as db:
        sess = DetectionSession(id="pytest-sess-1", name="CRUD Test", source_type="synthetic_demo", status="completed")
        db.add(sess)
        db.flush()
        db.add(AnalyticsEvent(session_id="pytest-sess-1", event_type="alert", severity="warning", message="Test alert"))
        db.add(ZonePreset(name="Pytest Zone", preset_type="polygon", geometry_json={"points": [[0.1, 0.1], [0.4, 0.1], [0.4, 0.4]]}))
        db.add(ModelConfig(name="Pytest Config", model_file="yolo11n.pt", tracker_type="bytetrack"))

    with get_db_session() as db:
        fetched = db.get(DetectionSession, "pytest-sess-1")
        assert fetched is not None
        assert fetched.name == "CRUD Test"
        assert len(fetched.events) == 1
        db.delete(fetched)

        z = db.query(ZonePreset).filter_by(name="Pytest Zone").first()
        if z:
            db.delete(z)
        mc = db.query(ModelConfig).filter_by(name="Pytest Config").first()
        if mc:
            db.delete(mc)


def test_exports_csv_json_md() -> None:
    meta = {"id": "exp-1", "name": "Export Check", "model_name": "yolo11n.pt", "tracker_type": "botsort", "status": "completed"}
    summary = {
        "frames_analyzed": 20,
        "total_detections": 40,
        "unique_tracks": 2,
        "peak_active_tracks": 2,
        "class_counts": {"car": 1, "person": 1},
        "line_counts": {"Gate": {"in": 1, "out": 1, "total": 2}},
        "zones": {"Center": {"total_visits": 2, "peak_occupancy": 2, "avg_dwell_sec": 1.2, "max_dwell_sec": 1.8}},
        "crowd_density": {"avg_score": 0.4, "peak_score": 0.6, "level": "moderate"},
        "calibration": {"pixels_per_meter": 18.0, "speed_note": "Measured vs estimated."},
        "tracks": [
            {
                "track_id": 1,
                "class_name": "car",
                "frames_seen": 20,
                "duration_sec": 1.3,
                "distance_px": 150.0,
                "avg_speed_px_s": 115.0,
                "peak_speed_px_s": 130.0,
                "estimated_avg_kmh": 23.0,
                "estimated_peak_kmh": 26.0,
                "total_dwell_sec": 0.8,
            }
        ],
    }
    events = [{"event_type": "alert", "severity": "warning", "track_id": 1, "class_name": "car", "zone_name": "Center", "direction": "", "timestamp_sec": 0.5, "message": "Test"}]

    csv_out = export_csv(meta, summary, events)
    json_out = export_json(meta, summary, events)
    md_out = export_markdown(meta, summary, events)

    assert "exp-1" in csv_out and "avg_speed_px_s" in csv_out
    parsed = json.loads(json_out)
    assert parsed["session"]["id"] == "exp-1"
    assert parsed["summary"]["unique_tracks"] == 2
    assert "# ATG_ObjectTracking Report" in md_out
    assert "Virtual Line Crossings" in md_out


def test_pipeline_synthetic_demo_end_to_end(tmp_path: Path) -> None:
    demo = generate_synthetic_demo_video(tmp_path / "demo.mp4", num_frames=45)
    assert demo.exists() and demo.stat().st_size > 1000

    pipeline = VisionPipeline(
        model_manager=ModelManager(model_dir=tmp_path / "models"),
        tracker_type="botsort",
        detector_backend="synthetic",
    )
    res = pipeline.process_video(
        input_path=demo,
        output_video_path=tmp_path / "out.mp4",
        output_heatmap_path=tmp_path / "heat.png",
    )
    assert res["status"] == "completed"
    assert res["processed_frames"] == 45
    assert res["summary"]["unique_tracks"] >= 3
    assert Path(res["video_path"]).exists()
    assert Path(res["heatmap_path"]).exists()


def test_fastapi_routes_and_health() -> None:
    with TestClient(server.app) as client:
        # Instant /health
        h = client.get("/health")
        assert h.status_code == 200
        hb = h.json()
        assert hb["status"] == "ok"
        assert hb["service"] == "atg-object-tracking"
        assert isinstance(hb["model_loaded"], bool)

        # Workspace HTML
        root = client.get("/")
        assert root.status_code == 200
        assert "ATG_ObjectTracking" in root.text

        # Config, models, hardware
        assert client.get("/api/config").status_code == 200
        models = client.get("/api/models").json()["models"]
        assert any(m["id"] == "yolo11n.pt" for m in models)
        assert any(m["task"] == "segment" for m in models)
        assert any(m["task"] == "classify" for m in models)
        assert client.get("/api/hardware").status_code == 200

        # Benchmark on synthetic backend (fast, zero downloads)
        bench = client.post(
            "/api/models/benchmark",
            json={"model_name": "yolo11n.pt", "imgsz": 320, "iterations": 2, "backend": "synthetic"},
        )
        assert bench.status_code == 200
        assert bench.json()["avg_ms"] >= 0

        # Live frame tracking via base64 JSON
        frame = _make_colored_frame([(120, 120, 200, 170, (235, 165, 30))])
        _, buf = cv2.imencode(".jpg", frame)
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        rf = client.post(
            "/api/track/frame",
            json={"session_id": "api-live-test", "image": b64, "detector_backend": "synthetic"},
        )
        assert rf.status_code == 200
        rf_body = rf.json()
        assert rf_body["annotated_image"].startswith("data:image/jpeg;base64,")
        assert len(rf_body["tracks"]) >= 1

        # Zones CRUD
        zc = client.post(
            "/api/zones",
            json={
                "name": "API Test Line",
                "preset_type": "line",
                "geometry": {"points": [[0.2, 0.2], [0.8, 0.8]]},
                "color": "#38bdf8",
            },
        )
        assert zc.status_code == 201
        zid = zc.json()["zone"]["id"]
        assert any(z["id"] == zid for z in client.get("/api/zones").json()["zones"])
        assert client.delete(f"/api/zones/{zid}").status_code == 200

        # Background synthetic demo session -> poll -> export -> heatmap -> delete
        dv = client.post("/api/track/video", json={"demo": True, "demo_frames": 30, "tracker_type": "bytetrack"})
        assert dv.status_code == 200
        sid = dv.json()["session_id"]

        data = {}
        for _ in range(40):
            sr = client.get(f"/api/sessions/{sid}")
            assert sr.status_code == 200
            data = sr.json()
            if data["status"] in {"completed", "failed", "stopped"}:
                break
            time.sleep(0.15)
        assert data["status"] == "completed"
        assert data["unique_tracks"] >= 2

        assert client.get(f"/api/sessions/{sid}/export?format=csv").status_code == 200
        assert client.get(f"/api/sessions/{sid}/export?format=json").status_code == 200
        assert client.get(f"/api/sessions/{sid}/export?format=md").status_code == 200
        assert client.get(f"/api/sessions/{sid}/heatmap").status_code == 200
        assert client.get(f"/api/sessions/{sid}/video").status_code == 200
        assert client.get(f"/api/events?session_id={sid}").status_code == 200

        # Control & cleanup
        assert client.post(f"/api/sessions/{sid}/control", json={"action": "pause"}).status_code == 200
        assert client.delete(f"/api/sessions/{sid}").status_code == 200
        assert client.delete("/api/sessions/api-live-test").status_code == 200
