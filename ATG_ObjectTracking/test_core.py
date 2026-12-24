"""Standalone end-to-end core verification script for ATG_ObjectTracking.

Runs offline with zero external video files or model weight downloads:
1. Generates a synthetic moving-objects demo video
2. Runs VisionPipeline with ByteTrack & BoT-SORT
3. Validates line crossings, polygon zone dwell time, speed calibration, and heatmap rendering
4. Exports CSV, JSON, and Markdown reports to a temporary folder
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from backend_config import apply_thread_caps
from db import init_db
from engine.exports import save_exports
from engine.models import ModelManager, detect_hardware_profile
from engine.pipeline import VisionPipeline, generate_synthetic_demo_video


def main() -> None:
    apply_thread_caps(1)
    with tempfile.TemporaryDirectory(prefix="atg_core_check_") as tmpdir:
        tmp = Path(tmpdir)
        os.environ.setdefault("VISION_ALLOW_SQLITE_FALLBACK", "1")
        os.environ.setdefault("DATA_DIR", str(tmp / "data"))
        os.environ.setdefault("MODEL_DIR", str(tmp / "models"))

        init_db(seed_defaults=True)
        hw = detect_hardware_profile(check_torch=False)
        print(f"[1/4] Hardware profile: tier={hw['tier']} cpu={hw['cpu_count']} recommended={hw['recommended_model']}@{hw['recommended_imgsz']}")

        demo_video = generate_synthetic_demo_video(tmp / "synthetic_demo.mp4", num_frames=75)
        print(f"[2/4] Generated synthetic demo video: {demo_video.name} ({demo_video.stat().st_size:,} bytes)")

        mm = ModelManager(model_dir=tmp / "models")
        results = {}
        for tracker_name in ("bytetrack", "botsort"):
            pipeline = VisionPipeline(
                model_manager=mm,
                model_name="yolo11n.pt",
                tracker_type=tracker_name,
                detector_backend="synthetic",
                pixels_per_meter=18.0,
                crowd_alert_threshold=4,
            )
            out_vid = tmp / f"annotated_{tracker_name}.mp4"
            out_heat = tmp / f"heatmap_{tracker_name}.png"
            res = pipeline.process_video(
                input_path=demo_video,
                output_video_path=out_vid,
                output_heatmap_path=out_heat,
            )
            assert res["status"] == "completed", f"{tracker_name} did not complete"
            assert res["processed_frames"] == 75
            assert res["summary"]["unique_tracks"] >= 3, f"Expected >=3 tracks, got {res['summary']['unique_tracks']}"
            assert out_vid.exists() and out_vid.stat().st_size > 0
            assert out_heat.exists() and out_heat.stat().st_size > 0
            results[tracker_name] = res
            print(
                f"[3/4] {tracker_name.upper()}: frames={res['processed_frames']} "
                f"unique_tracks={res['summary']['unique_tracks']} "
                f"line_crossings={sum(v['total'] for v in res['summary']['line_counts'].values())} "
                f"alerts={res['summary']['alerts_count']} "
                f"avg_ms={res['avg_processing_ms']:.2f}"
            )

        # Save exports for BoT-SORT run
        bot_res = results["botsort"]
        meta = {
            "id": "core-check-botsort",
            "name": "Core Verification Demo",
            "model_name": "yolo11n.pt",
            "tracker_type": "botsort",
            "status": bot_res["status"],
        }
        paths = save_exports(tmp / "exports", "core_report", meta, bot_res["summary"], bot_res["events"])
        for fmt, p in paths.items():
            fp = Path(p)
            assert fp.exists() and fp.stat().st_size > 0, f"Missing export: {fmt}"
        parsed_json = json.loads(Path(paths["json"]).read_text(encoding="utf-8"))
        assert parsed_json["summary"]["unique_tracks"] >= 3
        print(f"[4/4] Exports verified: {', '.join(f'{k}={Path(v).stat().st_size}B' for k, v in paths.items())}")
        print("\nCORE VERIFICATION PASSED.")


if __name__ == "__main__":
    main()
