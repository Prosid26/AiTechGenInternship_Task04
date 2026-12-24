"""CSV, JSON, and Markdown report exporters for ATG_ObjectTracking sessions."""

from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


def _build_export_bundle(
    session_meta: Dict[str, Any],
    summary: Dict[str, Any],
    events: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "platform": "ATG_ObjectTracking",
        "session": session_meta,
        "summary": summary,
        "events": events if events is not None else summary.get("recent_events", []),
    }


def export_json(
    session_meta: Dict[str, Any],
    summary: Dict[str, Any],
    events: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """Serialize session analytics report as formatted JSON."""
    bundle = _build_export_bundle(session_meta, summary, events)
    return json.dumps(bundle, indent=2, default=str)


def export_csv(
    session_meta: Dict[str, Any],
    summary: Dict[str, Any],
    events: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """Export per-track analytics (speed, distance, dwell time) and key totals as CSV."""
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(
        [
            "session_id",
            "model_name",
            "tracker_type",
            "track_id",
            "class_name",
            "frames_seen",
            "duration_sec",
            "distance_px",
            "avg_speed_px_s",
            "peak_speed_px_s",
            "estimated_avg_kmh",
            "estimated_peak_kmh",
            "total_dwell_sec",
        ]
    )
    sid = session_meta.get("id", "")
    model_name = session_meta.get("model_name", "")
    tracker_type = session_meta.get("tracker_type", "")

    tracks = summary.get("tracks", [])
    if tracks:
        for row in tracks:
            writer.writerow(
                [
                    sid,
                    model_name,
                    tracker_type,
                    row.get("track_id", ""),
                    row.get("class_name", ""),
                    row.get("frames_seen", 0),
                    row.get("duration_sec", 0.0),
                    row.get("distance_px", 0.0),
                    row.get("avg_speed_px_s", 0.0),
                    row.get("peak_speed_px_s", 0.0),
                    row.get("estimated_avg_kmh", 0.0),
                    row.get("estimated_peak_kmh", 0.0),
                    row.get("total_dwell_sec", 0.0),
                ]
            )
    else:
        writer.writerow([sid, model_name, tracker_type, "", "none", 0, 0, 0, 0, 0, 0, 0, 0])

    # Include compact event appendix separated by blank line.
    evt_list = events if events is not None else summary.get("recent_events", [])
    if evt_list:
        writer.writerow([])
        writer.writerow(["event_type", "severity", "track_id", "class_name", "zone_name", "direction", "timestamp_sec", "message"])
        for evt in evt_list:
            writer.writerow(
                [
                    evt.get("event_type", ""),
                    evt.get("severity", ""),
                    evt.get("track_id", ""),
                    evt.get("class_name", ""),
                    evt.get("zone_name", ""),
                    evt.get("direction", ""),
                    evt.get("timestamp_sec", 0.0),
                    evt.get("message", ""),
                ]
            )

    return output.getvalue()


def export_markdown(
    session_meta: Dict[str, Any],
    summary: Dict[str, Any],
    events: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """Render a clean human-readable Markdown analytics report."""
    sid = session_meta.get("id", "unknown")
    name = session_meta.get("name", "Untitled Session")
    model_name = session_meta.get("model_name", "yolo11n.pt")
    tracker_type = session_meta.get("tracker_type", "bytetrack")
    status = session_meta.get("status", "unknown")
    crowd = summary.get("crowd_density", {})
    calibration = summary.get("calibration", {})

    lines: List[str] = [
        f"# ATG_ObjectTracking Report — {name}",
        "",
        f"- **Session ID:** `{sid}`",
        f"- **Status:** `{status}`",
        f"- **Model:** `{model_name}`",
        f"- **Tracker:** `{tracker_type}`",
        f"- **Frames Analyzed:** {summary.get('frames_analyzed', 0)}",
        f"- **Unique Tracks:** {summary.get('unique_tracks', 0)}",
        f"- **Total Detections:** {summary.get('total_detections', 0)}",
        f"- **Peak Concurrent Objects:** {summary.get('peak_active_tracks', 0)}",
        f"- **Crowd Density (Avg / Peak):** {crowd.get('avg_score', 0.0):.3f} / {crowd.get('peak_score', 0.0):.3f} (`{crowd.get('level', 'low')}`)",
        f"- **Calibration:** `{calibration.get('pixels_per_meter', 18.0)}` px/m — {calibration.get('speed_note', 'Measured px/s vs calibrated km/h estimate.')}",
        "",
    ]

    line_counts = summary.get("line_counts", {})
    lines.append("## Virtual Line Crossings")
    lines.append("")
    if line_counts:
        lines.append("| Line | IN | OUT | Total |")
        lines.append("| --- | ---: | ---: | ---: |")
        for line_name, counts in line_counts.items():
            lines.append(f"| {line_name} | {counts.get('in', 0)} | {counts.get('out', 0)} | {counts.get('total', 0)} |")
    else:
        lines.append("_No virtual lines configured._")
    lines.append("")

    zones = summary.get("zones", {})
    lines.append("## Polygon Zone Analytics")
    lines.append("")
    if zones:
        lines.append("| Zone | Visits | Peak Occ. | Avg Dwell (s) | Max Dwell (s) |")
        lines.append("| --- | ---: | ---: | ---: | ---: |")
        for z_name, z_data in zones.items():
            lines.append(
                f"| {z_name} | {z_data.get('total_visits', 0)} | {z_data.get('peak_occupancy', 0)} | "
                f"{z_data.get('avg_dwell_sec', 0.0):.2f} | {z_data.get('max_dwell_sec', 0.0):.2f} |"
            )
    else:
        lines.append("_No polygon zones configured._")
    lines.append("")

    class_counts = summary.get("class_counts", {})
    lines.append("## Class Distribution")
    lines.append("")
    if class_counts:
        for cls_name, cnt in sorted(class_counts.items(), key=lambda kv: (-kv[1], kv[0])):
            lines.append(f"- **{cls_name}:** {cnt}")
    else:
        lines.append("_No objects tracked._")
    lines.append("")

    tracks = summary.get("tracks", [])
    lines.append("## Per-Track Speed & Dwell Summary")
    lines.append("")
    if tracks:
        lines.append("| Track ID | Class | Duration (s) | Dist (px) | Avg px/s (measured) | Est. Avg km/h | Peak km/h | Dwell (s) |")
        lines.append("| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for row in tracks[:40]:
            lines.append(
                f"| #{row.get('track_id')} | {row.get('class_name')} | {row.get('duration_sec', 0.0):.2f} | "
                f"{row.get('distance_px', 0.0):.1f} | {row.get('avg_speed_px_s', 0.0):.2f} | "
                f"{row.get('estimated_avg_kmh', 0.0):.2f} | {row.get('estimated_peak_kmh', 0.0):.2f} | "
                f"{row.get('total_dwell_sec', 0.0):.2f} |"
            )
    else:
        lines.append("_No track records available._")
    lines.append("")

    evt_list = events if events is not None else summary.get("recent_events", [])
    alerts = [e for e in evt_list if e.get("event_type") == "alert"]
    lines.append(f"## Alerts ({len(alerts)})")
    lines.append("")
    if alerts:
        for alert in alerts[-20:]:
            lines.append(f"- `t={alert.get('timestamp_sec', 0.0):.2f}s` **[{alert.get('severity', 'info').upper()}]** {alert.get('message', '')}")
    else:
        lines.append("_No threshold alerts triggered._")
    lines.append("")
    return "\n".join(lines)


def save_exports(
    output_dir: Path | str,
    prefix: str,
    session_meta: Dict[str, Any],
    summary: Dict[str, Any],
    events: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, str]:
    """Write CSV, JSON, and Markdown exports to disk and return their file paths."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / f"{prefix}.csv"
    json_path = out / f"{prefix}.json"
    md_path = out / f"{prefix}.md"

    csv_path.write_text(export_csv(session_meta, summary, events), encoding="utf-8")
    json_path.write_text(export_json(session_meta, summary, events), encoding="utf-8")
    md_path.write_text(export_markdown(session_meta, summary, events), encoding="utf-8")

    return {
        "csv": str(csv_path),
        "json": str(json_path),
        "md": str(md_path),
    }
