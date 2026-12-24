"""Optional preserved Streamlit UI for local desktop workflows.

Run locally with:
    streamlit run app.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import streamlit as st

from backend_config import apply_thread_caps, get_config
from db import init_db
from engine.exports import export_csv, export_json, export_markdown
from engine.models import MODEL_CATALOG, ModelManager, detect_hardware_profile
from engine.pipeline import VisionPipeline, generate_synthetic_demo_video, new_session_id

cfg = get_config()
apply_thread_caps(cfg.omp_num_threads)
init_db(seed_defaults=True)

st.set_page_config(
    page_title="ATG_ObjectTracking (Local Studio)",
    page_icon="🎯",
    layout="wide",
)

st.title("ATG_ObjectTracking — Local Streamlit Studio")
st.caption("Optional local UI preserving Sightline workflows. Primary deployed UI is served at http://127.0.0.1:8500.")

with st.sidebar:
    st.header("Pipeline Settings")
    model_names = [m["id"] for m in MODEL_CATALOG]
    model_name = st.selectbox("Model", model_names, index=0)
    tracker_type = st.selectbox("Tracker", ["bytetrack", "botsort"], index=0)
    conf_thresh = st.slider("Confidence threshold", 0.1, 0.9, float(cfg.conf_threshold), 0.05)
    iou_thresh = st.slider("IoU threshold", 0.1, 0.9, float(cfg.iou_threshold), 0.05)
    imgsz = st.select_slider("Image size", options=[224, 320, 416, 640], value=int(cfg.default_imgsz))
    pixels_per_meter = st.number_input("Calibration (px/m)", min_value=1.0, max_value=200.0, value=18.0)
    detector_backend = st.selectbox("Detector backend", ["auto", "synthetic", "yolo"], index=0)

    hw = detect_hardware_profile(check_torch=False)
    st.divider()
    st.markdown(f"**Hardware Tier:** `{hw['tier']}`")
    st.markdown(f"**CPU Cores:** `{hw['cpu_count']}` | **Thread Cap:** `{hw['thread_cap']}`")

col_left, col_right = st.columns([2, 1])

with col_left:
    mode = st.radio("Source", ["Synthetic Demo Video", "Upload Video (MP4/AVI/MOV)"], horizontal=True)
    uploaded_file = None
    demo_frames = 75
    if mode == "Upload Video (MP4/AVI/MOV)":
        uploaded_file = st.file_uploader("Upload video", type=["mp4", "avi", "mov", "mkv"])
    else:
        demo_frames = st.slider("Demo frame count", 30, 180, 75, 15)

    run_btn = st.button("Run Tracking Session", type="primary")

if run_btn:
    mm = ModelManager(model_dir=cfg.model_dir)
    backend = "synthetic" if (mode.startswith("Synthetic") and detector_backend == "auto") else detector_backend
    pipeline = VisionPipeline(
        model_manager=mm,
        model_name=model_name,
        tracker_type=tracker_type,
        conf_threshold=conf_thresh,
        iou_threshold=iou_thresh,
        imgsz=imgsz,
        pixels_per_meter=pixels_per_meter,
        detector_backend=backend,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        if mode.startswith("Synthetic"):
            in_video = generate_synthetic_demo_video(tmp / "demo.mp4", num_frames=demo_frames)
        elif uploaded_file is not None:
            in_video = tmp / uploaded_file.name
            in_video.write_bytes(uploaded_file.read())
        else:
            st.error("Please upload a video file first.")
            st.stop()

        out_video = tmp / "annotated.mp4"
        out_heat = tmp / "heatmap.png"
        progress = st.progress(0, text="Processing frames...")

        def _cb(info: dict) -> None:
            total = max(1, info.get("total_frames", 1))
            done = info.get("processed_frames", 0)
            progress.progress(min(1.0, done / total), text=f"Frame {done}/{total} ({info.get('unique_tracks', 0)} tracks)")

        result = pipeline.process_video(
            input_path=in_video,
            output_video_path=out_video,
            output_heatmap_path=out_heat,
            progress_cb=_cb,
        )
        progress.empty()

        summary = result["summary"]
        sid = new_session_id()
        meta = {
            "id": sid,
            "name": f"Streamlit {mode}",
            "model_name": model_name,
            "tracker_type": tracker_type,
            "status": result["status"],
        }

        with col_right:
            st.metric("Unique Tracks", summary["unique_tracks"])
            st.metric("Total Detections", summary["total_detections"])
            st.metric("Avg Frame Time", f"{result['avg_processing_ms']:.1f} ms")
            st.metric("Alerts", summary["alerts_count"])

        tab_heat, tab_data, tab_export = st.tabs(["Spatial Heatmap", "Speed & Zone Analytics", "Exports"])
        with tab_heat:
            if out_heat.exists():
                img_bgr = cv2.imread(str(out_heat))
                if img_bgr is not None:
                    st.image(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), caption="2D Spatial Heatmap Overlay")
        with tab_data:
            st.json(summary)
        with tab_export:
            st.download_button("Download CSV", export_csv(meta, summary), f"{sid}.csv", "text/csv")
            st.download_button("Download JSON", export_json(meta, summary), f"{sid}.json", "application/json")
            st.download_button("Download Markdown", export_markdown(meta, summary), f"{sid}.md", "text/markdown")
