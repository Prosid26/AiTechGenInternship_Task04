"""Sightline-style spatial & behavioral analytics engine.

Provides:
- Virtual line crossings (directional IN/OUT)
- Polygon zone occupancy & per-track dwell time
- Measured pixel speed (px/s) vs calibrated speed estimate (km/h)
- Crowd density score & alerts
- Track appearance / disappearance lifecycle events
- 2D spatial heatmap matrix accumulation & PNG overlay rendering
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from engine.tracker import TrackState


def _ccw(ax: float, ay: float, bx: float, by: float, cx: float, cy: float) -> float:
    return (cy - ay) * (bx - ax) - (by - ay) * (cx - ax)


def _segments_intersect(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    q1: Tuple[float, float],
    q2: Tuple[float, float],
) -> bool:
    o1 = _ccw(p1[0], p1[1], p2[0], p2[1], q1[0], q1[1])
    o2 = _ccw(p1[0], p1[1], p2[0], p2[1], q2[0], q2[1])
    o3 = _ccw(q1[0], q1[1], q2[0], q2[1], p1[0], p1[1])
    o4 = _ccw(q1[0], q1[1], q2[0], q2[1], p2[0], p2[1])
    return (o1 * o2 < 0.0) and (o3 * o4 < 0.0)


def _scale_points(
    points: Sequence[Sequence[float]],
    width: int,
    height: int,
) -> List[Tuple[float, float]]:
    """Convert normalized [0..1] coordinates to pixels, leaving pixel coordinates intact."""
    if not points:
        return []
    is_normalized = all(0.0 <= float(p[0]) <= 1.5 and 0.0 <= float(p[1]) <= 1.5 for p in points)
    scaled: List[Tuple[float, float]] = []
    for p in points:
        x = float(p[0]) * width if is_normalized else float(p[0])
        y = float(p[1]) * height if is_normalized else float(p[1])
        scaled.append((x, y))
    return scaled


def _hex_to_bgr(hex_color: str, fallback: Tuple[int, int, int] = (248, 189, 56)) -> Tuple[int, int, int]:
    cleaned = (hex_color or "").strip().lstrip("#")
    if len(cleaned) != 6:
        return fallback
    try:
        r = int(cleaned[0:2], 16)
        g = int(cleaned[2:4], 16)
        b = int(cleaned[4:6], 16)
        return (b, g, r)
    except ValueError:
        return fallback


@dataclass
class LineDefinition:
    name: str
    points: List[List[float]]  # Two endpoints [[x1, y1], [x2, y2]], normalized or pixel
    color: str = "#38bdf8"
    in_label: str = "IN"
    out_label: str = "OUT"
    alert_threshold: int = 0

    @classmethod
    def from_preset(cls, preset: Dict[str, Any]) -> "LineDefinition":
        geom = preset.get("geometry") or preset.get("geometry_json") or {}
        labels = preset.get("direction_labels") or preset.get("direction_labels_json") or {}
        return cls(
            name=str(preset.get("name", "Line")),
            points=geom.get("points", [[0.5, 0.1], [0.5, 0.9]]),
            color=str(preset.get("color", "#38bdf8")),
            in_label=str(labels.get("in", "IN")),
            out_label=str(labels.get("out", "OUT")),
            alert_threshold=int(preset.get("alert_threshold", 0) or 0),
        )


@dataclass
class ZoneDefinition:
    name: str
    points: List[List[float]]  # >=3 polygon vertices [[x, y], ...], normalized or pixel
    color: str = "#a78bfa"
    alert_threshold: int = 0
    dwell_alert_sec: float = 0.0

    @classmethod
    def from_preset(cls, preset: Dict[str, Any]) -> "ZoneDefinition":
        geom = preset.get("geometry") or preset.get("geometry_json") or {}
        return cls(
            name=str(preset.get("name", "Zone")),
            points=geom.get("points", [[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]]),
            color=str(preset.get("color", "#a78bfa")),
            alert_threshold=int(preset.get("alert_threshold", 0) or 0),
            dwell_alert_sec=float(preset.get("dwell_alert_sec", 0.0) or 0.0),
        )


@dataclass
class TrackAnalyticsRecord:
    track_id: int
    class_name: str
    first_seen_sec: float
    last_seen_sec: float
    first_frame: int
    last_frame: int
    prev_center: Optional[Tuple[float, float]] = None
    last_center: Optional[Tuple[float, float]] = None
    total_distance_px: float = 0.0
    speed_samples_px_s: List[float] = field(default_factory=list)
    peak_speed_px_s: float = 0.0
    last_speed_px_s: float = 0.0
    zone_enter_times: Dict[str, float] = field(default_factory=dict)
    zone_dwell_sec: Dict[str, float] = field(default_factory=dict)
    zone_alerted: set[str] = field(default_factory=set)
    disappeared: bool = False


class AnalyticsEngine:
    """Computes real-time and cumulative analytics over tracked objects."""

    def __init__(
        self,
        lines: Optional[Sequence[LineDefinition]] = None,
        zones: Optional[Sequence[ZoneDefinition]] = None,
        pixels_per_meter: float = 18.0,
        crowd_alert_threshold: int = 6,
        heatmap_bins: Tuple[int, int] = (48, 32),
        frame_width: int = 640,
        frame_height: int = 360,
    ) -> None:
        self.lines: List[LineDefinition] = list(lines) if lines is not None else [
            LineDefinition(
                name="Main Gate Line",
                points=[[0.50, 0.08], [0.50, 0.92]],
                color="#38bdf8",
                in_label="EAST",
                out_label="WEST",
            )
        ]
        self.zones: List[ZoneDefinition] = list(zones) if zones is not None else [
            ZoneDefinition(
                name="Central Monitoring Zone",
                points=[[0.28, 0.22], [0.72, 0.22], [0.72, 0.78], [0.28, 0.78]],
                color="#a78bfa",
                alert_threshold=4,
                dwell_alert_sec=3.0,
            )
        ]
        self.pixels_per_meter = max(0.1, float(pixels_per_meter))
        self.crowd_alert_threshold = max(1, int(crowd_alert_threshold))
        self.heatmap_w, self.heatmap_h = int(heatmap_bins[0]), int(heatmap_bins[1])
        self.frame_width = max(1, int(frame_width))
        self.frame_height = max(1, int(frame_height))

        self.reset()

    def reset(self) -> None:
        self._records: Dict[int, TrackAnalyticsRecord] = {}
        self._line_counts: Dict[str, Dict[str, int]] = {
            line.name: {"in": 0, "out": 0, "total": 0} for line in self.lines
        }
        self._line_crossed_last: Dict[Tuple[int, str], int] = {}
        self._zone_occupancy: Dict[str, int] = {zone.name: 0 for zone in self.zones}
        self._zone_peak_occupancy: Dict[str, int] = {zone.name: 0 for zone in self.zones}
        self._zone_visits: Dict[str, int] = {zone.name: 0 for zone in self.zones}
        self._zone_alert_active: Dict[str, bool] = {zone.name: False for zone in self.zones}
        self._crowd_alert_active: bool = False
        self._class_counts: Counter[str] = Counter()
        self._frame_counts: int = 0
        self._total_detections: int = 0
        self._peak_active: int = 0
        self._density_history: List[float] = []
        self._events: List[Dict[str, Any]] = []
        self._heatmap = np.zeros((self.heatmap_h, self.heatmap_w), dtype=np.float32)

    def configure_presets(
        self,
        presets: Sequence[Dict[str, Any]],
        pixels_per_meter: Optional[float] = None,
    ) -> None:
        lines: List[LineDefinition] = []
        zones: List[ZoneDefinition] = []
        for preset in presets:
            if not preset.get("is_active", True):
                continue
            ptype = str(preset.get("preset_type", "polygon")).lower()
            if ptype == "line":
                lines.append(LineDefinition.from_preset(preset))
            else:
                zones.append(ZoneDefinition.from_preset(preset))
        self.lines = lines
        self.zones = zones
        if pixels_per_meter is not None:
            self.pixels_per_meter = max(0.1, float(pixels_per_meter))
        self.reset()

    def _emit_event(
        self,
        event_type: str,
        message: str,
        frame_index: int,
        timestamp_sec: float,
        severity: str = "info",
        track_id: Optional[int] = None,
        class_name: Optional[str] = None,
        zone_name: Optional[str] = None,
        direction: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        evt = {
            "event_type": event_type,
            "severity": severity,
            "track_id": track_id,
            "class_name": class_name,
            "zone_name": zone_name,
            "direction": direction,
            "message": message,
            "frame_index": int(frame_index),
            "timestamp_sec": round(float(timestamp_sec), 3),
            "metadata": metadata or {},
        }
        self._events.append(evt)
        # Keep in-memory event ring bounded for 512 MB deployments.
        if len(self._events) > 2000:
            self._events = self._events[-1500:]
        return evt

    def _accumulate_heatmap(self, cx: float, cy: float, weight: float = 1.0) -> None:
        gx = int(np.clip((cx / float(self.frame_width)) * self.heatmap_w, 0, self.heatmap_w - 1))
        gy = int(np.clip((cy / float(self.frame_height)) * self.heatmap_h, 0, self.heatmap_h - 1))
        self._heatmap[gy, gx] += float(weight)

    def _px_s_to_kmh(self, px_s: float) -> float:
        meters_per_sec = px_s / self.pixels_per_meter
        return meters_per_sec * 3.6

    def _density_level(self, score: float) -> str:
        if score >= 0.75:
            return "critical"
        if score >= 0.50:
            return "high"
        if score >= 0.25:
            return "moderate"
        return "low"

    def update(
        self,
        tracks: Sequence[TrackState],
        removed_tracks: Sequence[TrackState],
        frame_index: int,
        timestamp_sec: float,
        frame_width: Optional[int] = None,
        frame_height: Optional[int] = None,
        fps: float = 15.0,
    ) -> Dict[str, Any]:
        """Update analytics state for a single frame and return per-frame snapshot + new events."""
        if frame_width:
            self.frame_width = max(1, int(frame_width))
        if frame_height:
            self.frame_height = max(1, int(frame_height))

        self._frame_counts += 1
        self._total_detections += len(tracks)
        new_events: List[Dict[str, Any]] = []
        active_count = len(tracks)
        self._peak_active = max(self._peak_active, active_count)

        # Scaled zone polygons & lines for current frame dimensions
        scaled_lines = [(line, _scale_points(line.points, self.frame_width, self.frame_height)) for line in self.lines]
        scaled_zones = [
            (zone, np.array(_scale_points(zone.points, self.frame_width, self.frame_height), dtype=np.float32))
            for zone in self.zones
            if len(zone.points) >= 3
        ]

        zone_active_counts: Dict[str, int] = {z.name: 0 for z in self.zones}

        for trk in tracks:
            cx, cy = trk.center
            self._accumulate_heatmap(cx, cy, weight=1.0)

            rec = self._records.get(trk.track_id)
            if rec is None:
                rec = TrackAnalyticsRecord(
                    track_id=trk.track_id,
                    class_name=trk.class_name,
                    first_seen_sec=timestamp_sec,
                    last_seen_sec=timestamp_sec,
                    first_frame=frame_index,
                    last_frame=frame_index,
                    prev_center=(cx, cy),
                    last_center=(cx, cy),
                )
                self._records[trk.track_id] = rec
                self._class_counts[trk.class_name] += 1
                new_events.append(
                    self._emit_event(
                        event_type="appearance",
                        message=f"Track #{trk.track_id} ({trk.class_name}) entered frame.",
                        frame_index=frame_index,
                        timestamp_sec=timestamp_sec,
                        track_id=trk.track_id,
                        class_name=trk.class_name,
                    )
                )
            else:
                dt = max(1e-3, timestamp_sec - rec.last_seen_sec) if timestamp_sec > rec.last_seen_sec else (1.0 / max(1.0, fps))
                px_prev, py_prev = rec.last_center if rec.last_center is not None else (cx, cy)
                dist_px = float(np.hypot(cx - px_prev, cy - py_prev))
                speed_px_s = dist_px / dt
                # Clamp extreme teleport spikes (e.g. abrupt first jump)
                if dist_px < max(self.frame_width, self.frame_height) * 0.45:
                    rec.total_distance_px += dist_px
                    rec.last_speed_px_s = speed_px_s
                    rec.peak_speed_px_s = max(rec.peak_speed_px_s, speed_px_s)
                    rec.speed_samples_px_s.append(speed_px_s)
                    if len(rec.speed_samples_px_s) > 120:
                        rec.speed_samples_px_s = rec.speed_samples_px_s[-120:]

                rec.prev_center = (px_prev, py_prev)
                rec.last_center = (cx, cy)
                rec.last_seen_sec = timestamp_sec
                rec.last_frame = frame_index
                rec.class_name = trk.class_name

                # Virtual line crossings
                for line, pts in scaled_lines:
                    if len(pts) < 2:
                        continue
                    q1, q2 = pts[0], pts[1]
                    if _segments_intersect(rec.prev_center, rec.last_center, q1, q2):
                        cross = _ccw(q1[0], q1[1], q2[0], q2[1], cx, cy)
                        direction = "in" if cross > 0 else "out"
                        key = (trk.track_id, line.name)
                        if self._line_crossed_last.get(key) != frame_index:
                            self._line_crossed_last[key] = frame_index
                            bucket = self._line_counts.setdefault(line.name, {"in": 0, "out": 0, "total": 0})
                            bucket[direction] += 1
                            bucket["total"] += 1
                            label = line.in_label if direction == "in" else line.out_label
                            new_events.append(
                                self._emit_event(
                                    event_type="line_crossing",
                                    message=f"Track #{trk.track_id} ({trk.class_name}) crossed '{line.name}' ({label}).",
                                    frame_index=frame_index,
                                    timestamp_sec=timestamp_sec,
                                    track_id=trk.track_id,
                                    class_name=trk.class_name,
                                    zone_name=line.name,
                                    direction=label,
                                    metadata={
                                        "raw_direction": direction,
                                        "total_crossings": bucket["total"],
                                    },
                                )
                            )
                            if line.alert_threshold > 0 and bucket["total"] == line.alert_threshold:
                                new_events.append(
                                    self._emit_event(
                                        event_type="alert",
                                        severity="warning",
                                        message=f"Line '{line.name}' reached threshold ({line.alert_threshold} crossings).",
                                        frame_index=frame_index,
                                        timestamp_sec=timestamp_sec,
                                        zone_name=line.name,
                                        metadata={"threshold": line.alert_threshold, "value": bucket["total"]},
                                    )
                                )

            # Polygon zone occupancy & dwell time
            for zone, poly in scaled_zones:
                inside = cv2.pointPolygonTest(poly, (float(cx), float(cy)), False) >= 0
                if inside:
                    zone_active_counts[zone.name] = zone_active_counts.get(zone.name, 0) + 1
                    if zone.name not in rec.zone_enter_times:
                        rec.zone_enter_times[zone.name] = timestamp_sec
                        self._zone_visits[zone.name] = self._zone_visits.get(zone.name, 0) + 1
                        new_events.append(
                            self._emit_event(
                                event_type="zone_enter",
                                message=f"Track #{trk.track_id} ({trk.class_name}) entered zone '{zone.name}'.",
                                frame_index=frame_index,
                                timestamp_sec=timestamp_sec,
                                track_id=trk.track_id,
                                class_name=trk.class_name,
                                zone_name=zone.name,
                                direction="enter",
                            )
                        )
                    else:
                        dwell_now = max(0.0, timestamp_sec - rec.zone_enter_times[zone.name])
                        if (
                            zone.dwell_alert_sec > 0
                            and dwell_now >= zone.dwell_alert_sec
                            and zone.name not in rec.zone_alerted
                        ):
                            rec.zone_alerted.add(zone.name)
                            new_events.append(
                                self._emit_event(
                                    event_type="alert",
                                    severity="warning",
                                    message=(
                                        f"Dwell alert: Track #{trk.track_id} stayed in '{zone.name}' "
                                        f"for {dwell_now:.1f}s (limit {zone.dwell_alert_sec:.1f}s)."
                                    ),
                                    frame_index=frame_index,
                                    timestamp_sec=timestamp_sec,
                                    track_id=trk.track_id,
                                    class_name=trk.class_name,
                                    zone_name=zone.name,
                                    metadata={"dwell_sec": round(dwell_now, 2)},
                                )
                            )
                elif zone.name in rec.zone_enter_times:
                    entered_at = rec.zone_enter_times.pop(zone.name)
                    elapsed = max(0.0, timestamp_sec - entered_at)
                    rec.zone_dwell_sec[zone.name] = rec.zone_dwell_sec.get(zone.name, 0.0) + elapsed
                    rec.zone_alerted.discard(zone.name)
                    new_events.append(
                        self._emit_event(
                            event_type="zone_exit",
                            message=f"Track #{trk.track_id} ({trk.class_name}) exited '{zone.name}' ({elapsed:.1f}s).",
                            frame_index=frame_index,
                            timestamp_sec=timestamp_sec,
                            track_id=trk.track_id,
                            class_name=trk.class_name,
                            zone_name=zone.name,
                            direction="exit",
                            metadata={"dwell_sec": round(elapsed, 2)},
                        )
                    )

        # Handle disappeared tracks
        for r_trk in removed_tracks:
            rec = self._records.get(r_trk.track_id)
            if rec is not None and not rec.disappeared:
                rec.disappeared = True
                for z_name, entered_at in list(rec.zone_enter_times.items()):
                    elapsed = max(0.0, timestamp_sec - entered_at)
                    rec.zone_dwell_sec[z_name] = rec.zone_dwell_sec.get(z_name, 0.0) + elapsed
                rec.zone_enter_times.clear()
                new_events.append(
                    self._emit_event(
                        event_type="disappearance",
                        message=f"Track #{r_trk.track_id} ({r_trk.class_name}) left scene.",
                        frame_index=frame_index,
                        timestamp_sec=timestamp_sec,
                        track_id=r_trk.track_id,
                        class_name=r_trk.class_name,
                    )
                )

        # Update zone occupancy metrics & threshold alerts
        self._zone_occupancy = zone_active_counts
        for zone in self.zones:
            occ = zone_active_counts.get(zone.name, 0)
            self._zone_peak_occupancy[zone.name] = max(self._zone_peak_occupancy.get(zone.name, 0), occ)
            if zone.alert_threshold > 0:
                if occ >= zone.alert_threshold and not self._zone_alert_active.get(zone.name, False):
                    self._zone_alert_active[zone.name] = True
                    new_events.append(
                        self._emit_event(
                            event_type="alert",
                            severity="high",
                            message=(
                                f"Zone occupancy alert: '{zone.name}' has {occ} objects "
                                f"(threshold {zone.alert_threshold})."
                            ),
                            frame_index=frame_index,
                            timestamp_sec=timestamp_sec,
                            zone_name=zone.name,
                            metadata={"occupancy": occ, "threshold": zone.alert_threshold},
                        )
                    )
                elif occ < zone.alert_threshold:
                    self._zone_alert_active[zone.name] = False

        # Crowd density score (normalized against configurable crowd threshold + 25% headroom)
        denom = float(max(1, self.crowd_alert_threshold)) * 1.25
        density_score = float(np.clip(active_count / denom, 0.0, 1.0))
        self._density_history.append(density_score)
        if len(self._density_history) > 300:
            self._density_history = self._density_history[-300:]

        if active_count >= self.crowd_alert_threshold and not self._crowd_alert_active:
            self._crowd_alert_active = True
            new_events.append(
                self._emit_event(
                    event_type="alert",
                    severity="high",
                    message=f"Crowd density alert: {active_count} active objects (threshold {self.crowd_alert_threshold}).",
                    frame_index=frame_index,
                    timestamp_sec=timestamp_sec,
                    metadata={"active_objects": active_count, "threshold": self.crowd_alert_threshold},
                )
            )
        elif active_count < max(1, self.crowd_alert_threshold - 1):
            self._crowd_alert_active = False

        # Build per-frame snapshot
        return {
            "active_tracks": active_count,
            "unique_tracks": len(self._records),
            "crowd_density_score": round(density_score, 3),
            "crowd_density_level": self._density_level(density_score),
            "line_counts": {k: dict(v) for k, v in self._line_counts.items()},
            "zone_occupancy": dict(self._zone_occupancy),
            "new_events": new_events,
            "track_speeds": {
                str(t.track_id): {
                    "measured_px_s": round(self._records[t.track_id].last_speed_px_s, 2),
                    "estimated_kmh": round(self._px_s_to_kmh(self._records[t.track_id].last_speed_px_s), 2),
                }
                for t in tracks
                if t.track_id in self._records
            },
        }

    def get_summary(self) -> Dict[str, Any]:
        """Return full cumulative summary including measured vs calibrated speed table."""
        speed_rows: List[Dict[str, Any]] = []
        zone_dwell_totals: Dict[str, List[float]] = defaultdict(list)

        for tid in sorted(self._records.keys()):
            rec = self._records[tid]
            avg_px_s = float(np.mean(rec.speed_samples_px_s)) if rec.speed_samples_px_s else 0.0
            total_dwell = sum(rec.zone_dwell_sec.values())
            for z_name, enter_ts in rec.zone_enter_times.items():
                pending = max(0.0, rec.last_seen_sec - enter_ts)
                total_dwell += pending
                zone_dwell_totals[z_name].append(rec.zone_dwell_sec.get(z_name, 0.0) + pending)
            for z_name, dwell_val in rec.zone_dwell_sec.items():
                if z_name not in rec.zone_enter_times:
                    zone_dwell_totals[z_name].append(dwell_val)

            speed_rows.append(
                {
                    "track_id": rec.track_id,
                    "class_name": rec.class_name,
                    "frames_seen": max(1, rec.last_frame - rec.first_frame + 1),
                    "duration_sec": round(max(0.0, rec.last_seen_sec - rec.first_seen_sec), 2),
                    "distance_px": round(rec.total_distance_px, 1),
                    "avg_speed_px_s": round(avg_px_s, 2),
                    "peak_speed_px_s": round(rec.peak_speed_px_s, 2),
                    "estimated_avg_kmh": round(self._px_s_to_kmh(avg_px_s), 2),
                    "estimated_peak_kmh": round(self._px_s_to_kmh(rec.peak_speed_px_s), 2),
                    "total_dwell_sec": round(total_dwell, 2),
                }
            )

        zones_summary: Dict[str, Any] = {}
        for zone in self.zones:
            dwells = zone_dwell_totals.get(zone.name, [])
            zones_summary[zone.name] = {
                "current_occupancy": self._zone_occupancy.get(zone.name, 0),
                "peak_occupancy": self._zone_peak_occupancy.get(zone.name, 0),
                "total_visits": self._zone_visits.get(zone.name, 0),
                "avg_dwell_sec": round(float(np.mean(dwells)), 2) if dwells else 0.0,
                "max_dwell_sec": round(float(np.max(dwells)), 2) if dwells else 0.0,
                "alert_threshold": zone.alert_threshold,
                "dwell_alert_sec": zone.dwell_alert_sec,
            }

        avg_density = float(np.mean(self._density_history)) if self._density_history else 0.0
        peak_density = float(np.max(self._density_history)) if self._density_history else 0.0
        alerts = [e for e in self._events if e["event_type"] == "alert"]

        return {
            "frames_analyzed": self._frame_counts,
            "total_detections": self._total_detections,
            "unique_tracks": len(self._records),
            "peak_active_tracks": self._peak_active,
            "class_counts": dict(self._class_counts),
            "line_counts": {k: dict(v) for k, v in self._line_counts.items()},
            "zones": zones_summary,
            "crowd_density": {
                "current_score": round(self._density_history[-1], 3) if self._density_history else 0.0,
                "avg_score": round(avg_density, 3),
                "peak_score": round(peak_density, 3),
                "level": self._density_level(avg_density),
                "alert_threshold": self.crowd_alert_threshold,
            },
            "calibration": {
                "pixels_per_meter": self.pixels_per_meter,
                "speed_note": (
                    "Pixel speed (px/s) is directly measured from tracked centroids. "
                    "km/h values are calibrated estimates using pixels_per_meter."
                ),
            },
            "tracks": speed_rows,
            "alerts_count": len(alerts),
            "events_count": len(self._events),
            "recent_events": self._events[-50:],
            "heatmap_meta": {
                "bins_w": self.heatmap_w,
                "bins_h": self.heatmap_h,
                "max_value": round(float(self._heatmap.max()), 2),
                "total_samples": round(float(self._heatmap.sum()), 1),
            },
        }

    def get_events(self) -> List[Dict[str, Any]]:
        return list(self._events)

    def get_heatmap_matrix(self) -> List[List[float]]:
        max_val = float(self._heatmap.max())
        norm = (self._heatmap / max_val) if max_val > 1e-6 else self._heatmap
        return [[round(float(v), 4) for v in row] for row in norm]

    def render_heatmap_image(
        self,
        width: Optional[int] = None,
        height: Optional[int] = None,
        background: Optional[np.ndarray] = None,
        alpha: float = 0.65,
    ) -> np.ndarray:
        """Render a high-contrast dark obsidian spatial heatmap overlay image (BGR)."""
        w = int(width or self.frame_width)
        h = int(height or self.frame_height)
        if background is not None and background.size > 0:
            base = cv2.resize(background, (w, h))
        else:
            base = np.full((h, w, 3), (18, 16, 14), dtype=np.uint8)
            # Subtle reference grid
            for gx in range(0, w, max(40, w // 8)):
                cv2.line(base, (gx, 0), (gx, h), (35, 32, 28), 1)
            for gy in range(0, h, max(40, h // 6)):
                cv2.line(base, (0, gy), (w, gy), (35, 32, 28), 1)

        heat = self._heatmap.copy()
        if heat.max() > 1e-6:
            heat_blur = cv2.GaussianBlur(heat, (0, 0), sigmaX=1.6, sigmaY=1.6)
            norm = cv2.normalize(heat_blur, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            resized = cv2.resize(norm, (w, h), interpolation=cv2.INTER_CUBIC)
            colored = cv2.applyColorMap(resized, cv2.COLORMAP_INFERNO)
            mask = (resized > 8).astype(np.float32)[..., None]
            blended = (base.astype(np.float32) * (1.0 - mask * alpha) + colored.astype(np.float32) * (mask * alpha)).astype(np.uint8)
        else:
            blended = base.copy()
            cv2.putText(
                blended,
                "No spatial track samples yet",
                (max(20, w // 2 - 140), h // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (148, 163, 184),
                1,
                cv2.LINE_AA,
            )

        self.draw_overlays(blended)
        return blended

    def draw_overlays(self, frame: np.ndarray) -> None:
        """Draw configured virtual lines and polygon zones onto a BGR frame in place."""
        h, w = frame.shape[:2]
        overlay = frame.copy()

        # Polygon zones
        for zone in self.zones:
            pts_list = _scale_points(zone.points, w, h)
            if len(pts_list) < 3:
                continue
            pts = np.array([[int(round(x)), int(round(y))] for x, y in pts_list], dtype=np.int32)
            color = _hex_to_bgr(zone.color, (250, 139, 167))
            cv2.fillPoly(overlay, [pts], color)
            cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=2, lineType=cv2.LINE_AA)
            occ = self._zone_occupancy.get(zone.name, 0)
            lx, ly = int(pts[0][0]) + 6, max(20, int(pts[0][1]) + 20)
            cv2.putText(
                frame,
                f"{zone.name}: {occ}",
                (lx, ly),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
                cv2.LINE_AA,
            )

        cv2.addWeighted(overlay, 0.14, frame, 0.86, 0, dst=frame)

        # Virtual counting lines
        for line in self.lines:
            pts_list = _scale_points(line.points, w, h)
            if len(pts_list) < 2:
                continue
            p1 = (int(round(pts_list[0][0])), int(round(pts_list[0][1])))
            p2 = (int(round(pts_list[1][0])), int(round(pts_list[1][1])))
            color = _hex_to_bgr(line.color, (248, 189, 56))
            cv2.line(frame, p1, p2, color, 2, lineType=cv2.LINE_AA)
            cv2.circle(frame, p1, 4, color, -1)
            cv2.circle(frame, p2, 4, color, -1)
            counts = self._line_counts.get(line.name, {"in": 0, "out": 0, "total": 0})
            mid_x = (p1[0] + p2[0]) // 2
            mid_y = max(22, min(p1[1], p2[1]) + 18)
            label = f"{line.name}  {line.in_label}:{counts['in']} {line.out_label}:{counts['out']}"
            cv2.putText(
                frame,
                label,
                (max(8, mid_x - 100), mid_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                label,
                (max(8, mid_x - 100), mid_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                color,
                1,
                cv2.LINE_AA,
            )
