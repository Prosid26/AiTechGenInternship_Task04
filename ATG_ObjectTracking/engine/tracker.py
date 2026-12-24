"""Pure-Python/NumPy/SciPy multi-object trackers: ByteTrack and BoT-SORT.

Zero Cython / lap / filterpy build dependencies so Python 3.12 Render deploys build cleanly.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class Detection:
    """Single-frame object detection."""

    bbox: np.ndarray  # [x1, y1, x2, y2]
    score: float
    class_id: int = 0
    class_name: str = "object"
    mask_polygon: Optional[List[List[float]]] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Detection":
        return cls(
            bbox=np.asarray(data["bbox"], dtype=np.float64),
            score=float(data.get("score", 0.0)),
            class_id=int(data.get("class_id", 0)),
            class_name=str(data.get("class_name", "object")),
            mask_polygon=data.get("mask_polygon"),
        )


def xyxy_to_xyah(bbox: np.ndarray) -> np.ndarray:
    """Convert [x1, y1, x2, y2] to [cx, cy, aspect_ratio, height]."""
    w = max(1.0, float(bbox[2] - bbox[0]))
    h = max(1.0, float(bbox[3] - bbox[1]))
    cx = float(bbox[0]) + w * 0.5
    cy = float(bbox[1]) + h * 0.5
    return np.array([cx, cy, w / h, h], dtype=np.float64)


def xyah_to_xyxy(xyah: np.ndarray) -> np.ndarray:
    """Convert [cx, cy, aspect_ratio, height] back to [x1, y1, x2, y2]."""
    cx, cy, a, h = float(xyah[0]), float(xyah[1]), float(xyah[2]), float(xyah[3])
    h = max(1.0, h)
    a = max(0.05, min(20.0, a))
    w = a * h
    return np.array([cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5], dtype=np.float64)


def iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Vectorized pairwise IoU matrix between two (N, 4) and (M, 4) xyxy arrays."""
    if boxes_a.size == 0 or boxes_b.size == 0:
        return np.zeros((boxes_a.shape[0], boxes_b.shape[0]), dtype=np.float64)

    a_x1 = boxes_a[:, 0:1]
    a_y1 = boxes_a[:, 1:2]
    a_x2 = boxes_a[:, 2:3]
    a_y2 = boxes_a[:, 3:4]

    b_x1 = boxes_b[None, :, 0]
    b_y1 = boxes_b[None, :, 1]
    b_x2 = boxes_b[None, :, 2]
    b_y2 = boxes_b[None, :, 3]

    inter_x1 = np.maximum(a_x1, b_x1)
    inter_y1 = np.maximum(a_y1, b_y1)
    inter_x2 = np.minimum(a_x2, b_x2)
    inter_y2 = np.minimum(a_y2, b_y2)

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = np.maximum(0.0, a_x2 - a_x1) * np.maximum(0.0, a_y2 - a_y1)
    area_b = np.maximum(0.0, b_x2 - b_x1) * np.maximum(0.0, b_y2 - b_y1)
    union = area_a + area_b - inter_area

    return np.where(union > 1e-6, inter_area / np.maximum(union, 1e-6), 0.0)


def linear_assignment(
    cost_matrix: np.ndarray,
    cost_limit: float,
) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    """Hungarian assignment via SciPy with maximum cost threshold."""
    n_rows, n_cols = cost_matrix.shape
    if n_rows == 0 or n_cols == 0:
        return [], list(range(n_rows)), list(range(n_cols))

    # Replace huge/invalid values to keep linear_sum_assignment numerically stable.
    safe_cost = np.where(np.isfinite(cost_matrix), cost_matrix, 1e6)
    row_ind, col_ind = linear_sum_assignment(safe_cost)

    matches: List[Tuple[int, int]] = []
    matched_rows = set()
    matched_cols = set()

    for r, c in zip(row_ind, col_ind):
        if safe_cost[r, c] <= cost_limit:
            matches.append((int(r), int(c)))
            matched_rows.add(int(r))
            matched_cols.add(int(c))

    unmatched_rows = [r for r in range(n_rows) if r not in matched_rows]
    unmatched_cols = [c for c in range(n_cols) if c not in matched_cols]
    return matches, unmatched_rows, unmatched_cols


class ConstantVelocityKalmanFilter:
    """8-state constant-velocity Kalman filter in [cx, cy, a, h, vx, vy, va, vh] space."""

    def __init__(self) -> None:
        dt = 1.0
        self._F = np.eye(8, dtype=np.float64)
        for i in range(4):
            self._F[i, i + 4] = dt
        self._H = np.eye(4, 8, dtype=np.float64)
        self._std_weight_position = 1.0 / 20.0
        self._std_weight_velocity = 1.0 / 160.0

    def initiate(self, measurement: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        mean = np.zeros(8, dtype=np.float64)
        mean[:4] = measurement
        h = max(10.0, float(measurement[3]))
        std = np.array(
            [
                2 * self._std_weight_position * h,
                2 * self._std_weight_position * h,
                1e-2,
                2 * self._std_weight_position * h,
                10 * self._std_weight_velocity * h,
                10 * self._std_weight_velocity * h,
                1e-5,
                10 * self._std_weight_velocity * h,
            ],
            dtype=np.float64,
        )
        cov = np.diag(np.square(std))
        return mean, cov

    def predict(self, mean: np.ndarray, cov: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        h = max(10.0, float(mean[3]))
        std_pos = [
            self._std_weight_position * h,
            self._std_weight_position * h,
            1e-2,
            self._std_weight_position * h,
        ]
        std_vel = [
            self._std_weight_velocity * h,
            self._std_weight_velocity * h,
            1e-5,
            self._std_weight_velocity * h,
        ]
        q = np.diag(np.square(np.array(std_pos + std_vel, dtype=np.float64)))
        pred_mean = self._F @ mean
        pred_mean[2] = max(0.05, min(20.0, pred_mean[2]))
        pred_mean[3] = max(4.0, pred_mean[3])
        pred_cov = self._F @ cov @ self._F.T + q
        return pred_mean, pred_cov

    def update(
        self,
        mean: np.ndarray,
        cov: np.ndarray,
        measurement: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        h = max(10.0, float(mean[3]))
        std_r = np.array(
            [
                self._std_weight_position * h,
                self._std_weight_position * h,
                1e-1,
                self._std_weight_position * h,
            ],
            dtype=np.float64,
        )
        r_mat = np.diag(np.square(std_r))
        projected_mean = self._H @ mean
        projected_cov = self._H @ cov @ self._H.T + r_mat

        # Solve S * K^T = H * P cleanly without explicit matrix inversion.
        kalman_gain = np.linalg.solve(projected_cov, self._H @ cov).T
        innovation = measurement - projected_mean
        new_mean = mean + kalman_gain @ innovation
        new_mean[2] = max(0.05, min(20.0, new_mean[2]))
        new_mean[3] = max(4.0, new_mean[3])
        identity = np.eye(8, dtype=np.float64)
        new_cov = (identity - kalman_gain @ self._H) @ cov
        return new_mean, new_cov


def extract_appearance_embedding(frame: Optional[np.ndarray], bbox: np.ndarray) -> Optional[np.ndarray]:
    """Extract an L2-normalized HSV color histogram descriptor for BoT-SORT Re-ID."""
    if frame is None or frame.size == 0:
        return None
    h_img, w_img = frame.shape[:2]
    x1 = max(0, min(w_img - 1, int(round(float(bbox[0])))))
    y1 = max(0, min(h_img - 1, int(round(float(bbox[1])))))
    x2 = max(x1 + 1, min(w_img, int(round(float(bbox[2])))))
    y2 = max(y1 + 1, min(h_img, int(round(float(bbox[3])))))
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0 or crop.shape[0] < 4 or crop.shape[1] < 4:
        return None

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h_hist = cv2.calcHist([hsv], [0], None, [16], [0, 180]).flatten()
    s_hist = cv2.calcHist([hsv], [1], None, [8], [0, 256]).flatten()
    v_hist = cv2.calcHist([hsv], [2], None, [8], [0, 256]).flatten()
    feat = np.concatenate([h_hist, s_hist, v_hist]).astype(np.float64)
    norm = float(np.linalg.norm(feat))
    if norm < 1e-6:
        return None
    return feat / norm


def cosine_distance_matrix(
    tracks: Sequence["TrackState"],
    features: Sequence[Optional[np.ndarray]],
) -> np.ndarray:
    """Compute pairwise cosine distance matrix (0=identical, 1=orthogonal/missing)."""
    n_t = len(tracks)
    n_d = len(features)
    dist = np.ones((n_t, n_d), dtype=np.float64)
    for i, trk in enumerate(tracks):
        t_feat = trk.smooth_feature
        if t_feat is None:
            continue
        for j, d_feat in enumerate(features):
            if d_feat is None:
                continue
            sim = float(np.dot(t_feat, d_feat))
            dist[i, j] = float(np.clip(1.0 - sim, 0.0, 1.0))
    return dist


class TrackState:
    """Active, tentatively tracked, or temporarily lost object track."""

    def __init__(
        self,
        track_id: int,
        detection: Detection,
        frame_index: int,
        timestamp_sec: float,
        kf: ConstantVelocityKalmanFilter,
        feature: Optional[np.ndarray] = None,
        trail_len: int = 32,
        ema_alpha: float = 0.85,
    ) -> None:
        self.track_id = track_id
        self.kf = kf
        self.mean, self.cov = self.kf.initiate(xyxy_to_xyah(detection.bbox))
        self.score = float(detection.score)
        self.class_id = int(detection.class_id)
        self.class_name = detection.class_name
        self.mask_polygon = detection.mask_polygon
        self.age = 1
        self.hits = 1
        self.time_since_update = 0
        self.state = "tracked"
        self.first_frame = frame_index
        self.last_frame = frame_index
        self.first_seen_sec = timestamp_sec
        self.last_seen_sec = timestamp_sec
        self.trail: Deque[Tuple[float, float]] = deque(maxlen=trail_len)
        cx, cy = self.center
        self.trail.append((cx, cy))
        self.ema_alpha = ema_alpha
        self.smooth_feature: Optional[np.ndarray] = feature.copy() if feature is not None else None
        self.last_bbox = detection.bbox.copy().astype(np.float64)

    @property
    def bbox(self) -> np.ndarray:
        return xyah_to_xyxy(self.mean[:4])

    @property
    def center(self) -> Tuple[float, float]:
        return float(self.mean[0]), float(self.mean[1])

    @property
    def velocity(self) -> Tuple[float, float]:
        return float(self.mean[4]), float(self.mean[5])

    def predict(self) -> np.ndarray:
        self.mean, self.cov = self.kf.predict(self.mean, self.cov)
        self.age += 1
        self.time_since_update += 1
        return self.bbox

    def apply_motion_shift(self, dx: float, dy: float) -> None:
        self.mean[0] += dx
        self.mean[1] += dy

    def update(
        self,
        detection: Detection,
        frame_index: int,
        timestamp_sec: float,
        feature: Optional[np.ndarray] = None,
    ) -> None:
        meas = xyxy_to_xyah(detection.bbox)
        self.mean, self.cov = self.kf.update(self.mean, self.cov, meas)
        self.last_bbox = detection.bbox.copy().astype(np.float64)
        self.score = float(detection.score)
        if detection.score >= 0.35 or self.hits < 3:
            self.class_id = int(detection.class_id)
            self.class_name = detection.class_name
        self.mask_polygon = detection.mask_polygon
        self.hits += 1
        self.time_since_update = 0
        self.state = "tracked"
        self.last_frame = frame_index
        self.last_seen_sec = timestamp_sec
        self.trail.append(self.center)
        if feature is not None:
            if self.smooth_feature is None:
                self.smooth_feature = feature.copy()
            else:
                blended = self.ema_alpha * self.smooth_feature + (1.0 - self.ema_alpha) * feature
                norm = float(np.linalg.norm(blended))
                if norm > 1e-6:
                    self.smooth_feature = blended / norm

    def to_dict(self) -> Dict[str, Any]:
        box = self.bbox
        cx, cy = self.center
        vx, vy = self.velocity
        return {
            "track_id": self.track_id,
            "bbox": [round(float(v), 2) for v in box.tolist()],
            "center": [round(cx, 2), round(cy, 2)],
            "velocity_px_frame": [round(vx, 3), round(vy, 3)],
            "score": round(self.score, 4),
            "class_id": self.class_id,
            "class_name": self.class_name,
            "state": self.state,
            "age": self.age,
            "hits": self.hits,
            "time_since_update": self.time_since_update,
            "trail": [[round(px, 1), round(py, 1)] for px, py in self.trail],
            "mask_polygon": self.mask_polygon,
        }


class GlobalMotionCompensator:
    """Lightweight camera translation estimator using sparse Lucas-Kanade optical flow."""

    def __init__(self) -> None:
        self._prev_gray: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._prev_gray = None

    def estimate_shift(self, frame: Optional[np.ndarray]) -> Tuple[float, float]:
        if frame is None or frame.size == 0:
            return 0.0, 0.0
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self._prev_gray is None or self._prev_gray.shape != gray.shape:
            self._prev_gray = gray
            return 0.0, 0.0

        pts_prev = cv2.goodFeaturesToTrack(
            self._prev_gray,
            maxCorners=120,
            qualityLevel=0.05,
            minDistance=15,
            blockSize=7,
        )
        if pts_prev is None or len(pts_prev) < 6:
            self._prev_gray = gray
            return 0.0, 0.0

        pts_curr, status, _ = cv2.calcOpticalFlowPyrLK(self._prev_gray, gray, pts_prev, None)
        self._prev_gray = gray
        if pts_curr is None or status is None:
            return 0.0, 0.0

        valid = status.flatten() == 1
        if int(np.sum(valid)) < 6:
            return 0.0, 0.0

        diffs = (pts_curr[valid] - pts_prev[valid]).reshape(-1, 2)
        dx = float(np.median(diffs[:, 0]))
        dy = float(np.median(diffs[:, 1]))
        # Guard against outlier jumps from large foreground objects.
        if abs(dx) > 40.0 or abs(dy) > 40.0:
            return 0.0, 0.0
        return dx, dy


class BaseTracker:
    """Shared lifecycle interface for ATG_ObjectTracking multi-object trackers."""

    name: str = "base"

    def update(
        self,
        detections: Sequence[Detection | Dict[str, Any]],
        frame: Optional[np.ndarray] = None,
        frame_index: Optional[int] = None,
        timestamp_sec: float = 0.0,
    ) -> List[TrackState]:
        raise NotImplementedError

    def reset(self) -> None:
        raise NotImplementedError


class ByteTracker(BaseTracker):
    """Pure-Python/NumPy/SciPy ByteTrack (two-stage high/low confidence Kalman + Hungarian)."""

    name: str = "bytetrack"

    def __init__(
        self,
        track_thresh: float = 0.45,
        low_thresh: float = 0.10,
        match_thresh: float = 0.80,
        second_match_thresh: float = 0.55,
        new_track_thresh: Optional[float] = None,
        track_buffer: int = 30,
        min_hits: int = 1,
        trail_len: int = 32,
    ) -> None:
        self.track_thresh = float(track_thresh)
        self.low_thresh = float(low_thresh)
        self.match_thresh = float(match_thresh)
        self.second_match_thresh = float(second_match_thresh)
        self.new_track_thresh = float(new_track_thresh if new_track_thresh is not None else track_thresh)
        self.track_buffer = max(1, int(track_buffer))
        self.min_hits = max(1, int(min_hits))
        self.trail_len = int(trail_len)

        self.kf = ConstantVelocityKalmanFilter()
        self._next_id = 1
        self._frame_count = 0
        self.tracked_tracks: List[TrackState] = []
        self.lost_tracks: List[TrackState] = []
        self.removed_ids: set[int] = set()
        self.last_removed_tracks: List[TrackState] = []

    def reset(self) -> None:
        self._next_id = 1
        self._frame_count = 0
        self.tracked_tracks.clear()
        self.lost_tracks.clear()
        self.removed_ids.clear()
        self.last_removed_tracks.clear()

    def _normalize_detections(self, detections: Sequence[Detection | Dict[str, Any]]) -> List[Detection]:
        parsed: List[Detection] = []
        for det in detections:
            item = det if isinstance(det, Detection) else Detection.from_dict(det)
            if item.bbox[2] > item.bbox[0] and item.bbox[3] > item.bbox[1]:
                parsed.append(item)
        return parsed

    def _extract_features(
        self,
        frame: Optional[np.ndarray],
        dets: Sequence[Detection],
    ) -> List[Optional[np.ndarray]]:
        return [None] * len(dets)

    def _first_stage_cost(
        self,
        tracks: Sequence[TrackState],
        dets: Sequence[Detection],
        det_features: Sequence[Optional[np.ndarray]],
    ) -> np.ndarray:
        t_boxes = np.array([t.bbox for t in tracks], dtype=np.float64)
        d_boxes = np.array([d.bbox for d in dets], dtype=np.float64)
        ious = iou_matrix(t_boxes, d_boxes)
        return 1.0 - ious

    def _prepare_motion(self, frame: Optional[np.ndarray]) -> Tuple[float, float]:
        return 0.0, 0.0

    def _init_track(
        self,
        det: Detection,
        frame_index: int,
        timestamp_sec: float,
        feature: Optional[np.ndarray],
    ) -> TrackState:
        tid = self._next_id
        self._next_id += 1
        return TrackState(
            track_id=tid,
            detection=det,
            frame_index=frame_index,
            timestamp_sec=timestamp_sec,
            kf=self.kf,
            feature=feature,
            trail_len=self.trail_len,
        )

    def update(
        self,
        detections: Sequence[Detection | Dict[str, Any]],
        frame: Optional[np.ndarray] = None,
        frame_index: Optional[int] = None,
        timestamp_sec: float = 0.0,
    ) -> List[TrackState]:
        self._frame_count += 1
        f_idx = self._frame_count if frame_index is None else int(frame_index)
        self.last_removed_tracks = []

        parsed = self._normalize_detections(detections)
        high_dets: List[Detection] = []
        low_dets: List[Detection] = []
        for det in parsed:
            if det.score >= self.track_thresh:
                high_dets.append(det)
            elif det.score >= self.low_thresh:
                low_dets.append(det)

        high_feats = self._extract_features(frame, high_dets)
        low_feats = self._extract_features(frame, low_dets)

        dx, dy = self._prepare_motion(frame)
        pool: List[TrackState] = self.tracked_tracks + self.lost_tracks
        for trk in pool:
            trk.predict()
            if dx != 0.0 or dy != 0.0:
                trk.apply_motion_shift(dx, dy)

        activated: List[TrackState] = []
        refind: List[TrackState] = []
        lost: List[TrackState] = []
        removed: List[TrackState] = []

        # Stage 1: match high-confidence detections against active + lost track pool.
        if pool and high_dets:
            cost_1 = self._first_stage_cost(pool, high_dets, high_feats)
            matches_1, unmatched_t_1, unmatched_d_1 = linear_assignment(cost_1, self.match_thresh)
        else:
            matches_1 = []
            unmatched_t_1 = list(range(len(pool)))
            unmatched_d_1 = list(range(len(high_dets)))

        for t_idx, d_idx in matches_1:
            trk = pool[t_idx]
            was_lost = trk.state == "lost"
            trk.update(high_dets[d_idx], f_idx, timestamp_sec, feature=high_feats[d_idx])
            if was_lost:
                refind.append(trk)
            else:
                activated.append(trk)

        # Stage 2: match low-confidence detections against remaining active tracked tracks only.
        r_tracked = [pool[i] for i in unmatched_t_1 if pool[i].state == "tracked"]
        r_lost = [pool[i] for i in unmatched_t_1 if pool[i].state == "lost"]

        if r_tracked and low_dets:
            t_boxes = np.array([t.bbox for t in r_tracked], dtype=np.float64)
            d_boxes = np.array([d.bbox for d in low_dets], dtype=np.float64)
            cost_2 = 1.0 - iou_matrix(t_boxes, d_boxes)
            matches_2, unmatched_t_2, _ = linear_assignment(cost_2, self.second_match_thresh)
        else:
            matches_2 = []
            unmatched_t_2 = list(range(len(r_tracked)))

        for t_idx, d_idx in matches_2:
            trk = r_tracked[t_idx]
            trk.update(low_dets[d_idx], f_idx, timestamp_sec, feature=low_feats[d_idx])
            activated.append(trk)

        for t_idx in unmatched_t_2:
            trk = r_tracked[t_idx]
            trk.state = "lost"
            lost.append(trk)

        for trk in r_lost:
            if trk.time_since_update > self.track_buffer:
                trk.state = "removed"
                removed.append(trk)
            else:
                lost.append(trk)

        # Stage 3: spawn new tracks from unmatched high-confidence detections.
        for d_idx in unmatched_d_1:
            det = high_dets[d_idx]
            if det.score >= self.new_track_thresh:
                new_trk = self._init_track(det, f_idx, timestamp_sec, high_feats[d_idx])
                activated.append(new_trk)

        # Deduplicate track lists safely.
        active_ids = set()
        next_tracked: List[TrackState] = []
        for trk in activated + refind:
            if trk.track_id not in active_ids:
                active_ids.add(trk.track_id)
                next_tracked.append(trk)

        lost_ids = set()
        next_lost: List[TrackState] = []
        for trk in lost:
            if trk.track_id not in active_ids and trk.track_id not in lost_ids:
                if trk.time_since_update > self.track_buffer:
                    trk.state = "removed"
                    removed.append(trk)
                else:
                    lost_ids.add(trk.track_id)
                    next_lost.append(trk)

        for trk in removed:
            self.removed_ids.add(trk.track_id)
        self.last_removed_tracks = removed

        self.tracked_tracks = next_tracked
        self.lost_tracks = next_lost

        return [t for t in self.tracked_tracks if t.hits >= self.min_hits or t.age <= 2]


class BoTSORTTracker(ByteTracker):
    """BoT-SORT tracker: ByteTrack + HSV appearance Re-ID + optional camera motion compensation."""

    name: str = "botsort"

    def __init__(
        self,
        track_thresh: float = 0.45,
        low_thresh: float = 0.10,
        match_thresh: float = 0.72,
        second_match_thresh: float = 0.55,
        new_track_thresh: Optional[float] = None,
        track_buffer: int = 40,
        min_hits: int = 1,
        trail_len: int = 32,
        appearance_weight: float = 0.35,
        use_gmc: bool = True,
        reid_rescue_thresh: float = 0.35,
    ) -> None:
        super().__init__(
            track_thresh=track_thresh,
            low_thresh=low_thresh,
            match_thresh=match_thresh,
            second_match_thresh=second_match_thresh,
            new_track_thresh=new_track_thresh,
            track_buffer=track_buffer,
            min_hits=min_hits,
            trail_len=trail_len,
        )
        self.appearance_weight = float(np.clip(appearance_weight, 0.0, 0.8))
        self.use_gmc = bool(use_gmc)
        self.reid_rescue_thresh = float(reid_rescue_thresh)
        self._gmc = GlobalMotionCompensator()

    def reset(self) -> None:
        super().reset()
        self._gmc.reset()

    def _prepare_motion(self, frame: Optional[np.ndarray]) -> Tuple[float, float]:
        if not self.use_gmc:
            return 0.0, 0.0
        return self._gmc.estimate_shift(frame)

    def _extract_features(
        self,
        frame: Optional[np.ndarray],
        dets: Sequence[Detection],
    ) -> List[Optional[np.ndarray]]:
        if frame is None:
            return [None] * len(dets)
        return [extract_appearance_embedding(frame, det.bbox) for det in dets]

    def _first_stage_cost(
        self,
        tracks: Sequence[TrackState],
        dets: Sequence[Detection],
        det_features: Sequence[Optional[np.ndarray]],
    ) -> np.ndarray:
        t_boxes = np.array([t.bbox for t in tracks], dtype=np.float64)
        d_boxes = np.array([d.bbox for d in dets], dtype=np.float64)
        iou_cost = 1.0 - iou_matrix(t_boxes, d_boxes)

        has_any_feat = any(f is not None for f in det_features) and any(
            t.smooth_feature is not None for t in tracks
        )
        if not has_any_feat or self.appearance_weight <= 0.0:
            return iou_cost

        app_cost = cosine_distance_matrix(tracks, det_features)
        # Fuse geometry and appearance; boost appearance-matching recovery for lost tracks.
        blended = (1.0 - self.appearance_weight) * iou_cost + self.appearance_weight * app_cost
        for i, trk in enumerate(tracks):
            for j in range(len(dets)):
                if trk.state == "lost" and app_cost[i, j] < self.reid_rescue_thresh:
                    blended[i, j] = min(blended[i, j], app_cost[i, j] + 0.25 * iou_cost[i, j])
        return np.minimum(iou_cost, blended)


def create_tracker(
    tracker_type: str = "bytetrack",
    conf_threshold: float = 0.35,
    iou_threshold: float = 0.45,
    track_buffer: int = 30,
    use_gmc: bool = True,
) -> BaseTracker:
    """Factory creating either a ByteTracker or BoTSORTTracker instance."""
    kind = (tracker_type or "bytetrack").strip().lower().replace("-", "").replace("_", "")
    match_thresh = float(np.clip(1.0 - iou_threshold + 0.25, 0.55, 0.90))
    if kind in {"botsort", "bot"}:
        return BoTSORTTracker(
            track_thresh=conf_threshold,
            low_thresh=max(0.05, conf_threshold * 0.25),
            match_thresh=min(0.82, match_thresh),
            track_buffer=max(track_buffer, 35),
            use_gmc=use_gmc,
        )
    return ByteTracker(
        track_thresh=conf_threshold,
        low_thresh=max(0.05, conf_threshold * 0.25),
        match_thresh=match_thresh,
        track_buffer=track_buffer,
    )
