"""YOLO11/YOLOv8 model catalog, hardware auto-tuning, lazy caching, and benchmarking."""

from __future__ import annotations

import logging
import os
import platform
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from backend_config import apply_thread_caps, get_config

logger = logging.getLogger(__name__)

# Curated catalog covering detect, segment, and classify tasks.
MODEL_CATALOG: List[Dict[str, Any]] = [
    {
        "id": "yolo11n.pt",
        "family": "YOLO11",
        "variant": "nano",
        "task": "detect",
        "params_m": 2.6,
        "size_mb": 5.4,
        "recommended_imgsz": 416,
        "cpu_friendly": True,
        "description": "Default fast CPU object detector with strong small-object recall.",
    },
    {
        "id": "yolo11s.pt",
        "family": "YOLO11",
        "variant": "small",
        "task": "detect",
        "params_m": 9.4,
        "size_mb": 18.4,
        "recommended_imgsz": 416,
        "cpu_friendly": False,
        "description": "Higher accuracy detector; best on local multi-core CPUs or GPUs.",
    },
    {
        "id": "yolo11n-seg.pt",
        "family": "YOLO11",
        "variant": "nano-seg",
        "task": "segment",
        "params_m": 2.9,
        "size_mb": 5.9,
        "recommended_imgsz": 416,
        "cpu_friendly": True,
        "description": "Instance segmentation model producing bounding boxes and pixel masks.",
    },
    {
        "id": "yolo11n-cls.pt",
        "family": "YOLO11",
        "variant": "nano-cls",
        "task": "classify",
        "params_m": 1.6,
        "size_mb": 3.2,
        "recommended_imgsz": 224,
        "cpu_friendly": True,
        "description": "Lightweight whole-frame scene classification model.",
    },
    {
        "id": "yolov8n.pt",
        "family": "YOLOv8",
        "variant": "nano",
        "task": "detect",
        "params_m": 3.2,
        "size_mb": 6.2,
        "recommended_imgsz": 416,
        "cpu_friendly": True,
        "description": "Proven YOLOv8 nano detector with broad ecosystem compatibility.",
    },
    {
        "id": "yolov8s.pt",
        "family": "YOLOv8",
        "variant": "small",
        "task": "detect",
        "params_m": 11.2,
        "size_mb": 21.5,
        "recommended_imgsz": 416,
        "cpu_friendly": False,
        "description": "Balanced YOLOv8 small detector for higher precision offline runs.",
    },
    {
        "id": "yolov8n-seg.pt",
        "family": "YOLOv8",
        "variant": "nano-seg",
        "task": "segment",
        "params_m": 3.4,
        "size_mb": 6.7,
        "recommended_imgsz": 416,
        "cpu_friendly": True,
        "description": "YOLOv8 nano instance segmentation model.",
    },
    {
        "id": "yolov8n-cls.pt",
        "family": "YOLOv8",
        "variant": "nano-cls",
        "task": "classify",
        "params_m": 2.7,
        "size_mb": 5.5,
        "recommended_imgsz": 224,
        "cpu_friendly": True,
        "description": "YOLOv8 nano image classification model.",
    },
]

_CATALOG_MAP = {item["id"]: item for item in MODEL_CATALOG}

# Standard COCO subset labels commonly used for UI filter presets.
COMMON_CLASSES: List[str] = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "truck",
    "backpack",
    "handbag",
    "suitcase",
    "dog",
    "cat",
]


def _get_total_ram_gb() -> Optional[float]:
    """Detect system RAM without requiring psutil."""
    try:
        if hasattr(os, "sysconf"):
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_size > 0:
                return round((pages * page_size) / (1024**3), 2)
    except (ValueError, OSError):
        pass

    if platform.system() == "Windows":
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(stat.ullTotalPhys / (1024**3), 2)
        except Exception:
            pass
    return None


def detect_hardware_profile(check_torch: bool = False) -> Dict[str, Any]:
    """Inspect runtime hardware and recommend safe CPU/RAM tuning defaults."""
    cfg = get_config()
    cpu_count = os.cpu_count() or 1
    ram_gb = _get_total_ram_gb()
    is_render = cfg.is_render
    low_memory = is_render or (ram_gb is not None and ram_gb < 2.0)

    cuda_available = False
    torch_version = None
    if check_torch:
        try:
            import torch

            torch_version = torch.__version__
            cuda_available = bool(torch.cuda.is_available())
        except Exception:
            pass

    if cuda_available:
        tier = "gpu"
        recommended_imgsz = 640
        recommended_model = "yolo11s.pt"
        thread_cap = min(4, cpu_count)
    elif low_memory:
        tier = "render-free-cpu"
        recommended_imgsz = 416
        recommended_model = "yolo11n.pt"
        thread_cap = 1
    else:
        tier = "laptop-cpu"
        recommended_imgsz = 416
        recommended_model = "yolo11n.pt"
        thread_cap = min(cfg.omp_num_threads, cpu_count)

    return {
        "os": f"{platform.system()} {platform.release()}",
        "architecture": platform.machine(),
        "python_version": platform.python_version(),
        "cpu_count": cpu_count,
        "ram_gb": ram_gb,
        "is_render": is_render,
        "tier": tier,
        "cuda_available": cuda_available,
        "torch_version": torch_version,
        "recommended_model": recommended_model,
        "recommended_imgsz": recommended_imgsz,
        "thread_cap": thread_cap,
        "omp_num_threads": os.getenv("OMP_NUM_THREADS", str(thread_cap)),
    }


def get_model_meta(model_name: str) -> Dict[str, Any]:
    if model_name in _CATALOG_MAP:
        return dict(_CATALOG_MAP[model_name])
    task = "detect"
    if "-seg" in model_name:
        task = "segment"
    elif "-cls" in model_name:
        task = "classify"
    return {
        "id": model_name,
        "family": "Custom",
        "variant": "custom",
        "task": task,
        "params_m": None,
        "size_mb": None,
        "recommended_imgsz": 416,
        "cpu_friendly": True,
        "description": "Custom local model checkpoint.",
    }


def inspect_dataset(dataset_path: str | Path) -> Dict[str, Any]:
    """Inspect a local image/video folder or YOLO dataset YAML without modifying files."""
    path = Path(dataset_path)
    if not path.exists():
        return {"exists": False, "path": str(path), "error": "Path does not exist."}

    if path.is_file() and path.suffix.lower() in {".yaml", ".yml"}:
        import yaml

        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        names = data.get("names", {})
        if isinstance(names, dict):
            class_list = [str(names[k]) for k in sorted(names.keys())]
        else:
            class_list = [str(n) for n in names]
        return {
            "exists": True,
            "type": "yolo_yaml",
            "path": str(path),
            "classes": class_list,
            "class_count": len(class_list),
            "train": data.get("train"),
            "val": data.get("val"),
        }

    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    video_exts = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
    images = 0
    videos = 0
    labels = 0
    if path.is_dir():
        for item in path.rglob("*"):
            if not item.is_file():
                continue
            ext = item.suffix.lower()
            if ext in image_exts:
                images += 1
            elif ext in video_exts:
                videos += 1
            elif ext == ".txt":
                labels += 1
    return {
        "exists": True,
        "type": "directory" if path.is_dir() else "file",
        "path": str(path),
        "images": images,
        "videos": videos,
        "label_files": labels,
    }


class SyntheticObjectDetector:
    """Fast OpenCV detector tailored for built-in synthetic demo scenes and zero-weight tests.

    Detects crisp high-contrast moving shapes against the studio dark background and maps
    color bands to semantic classes (person, car, truck, bicycle) so ByteTrack/BoT-SORT,
    zone occupancy, line crossings, speed estimation, and heatmaps run deterministically
    without downloading external weights.
    """

    COLOR_PROFILES: List[Tuple[str, int, Tuple[int, int, int], Tuple[int, int, int]]] = [
        # (class_name, class_id, lower_hsv, upper_hsv)
        ("car", 2, (95, 110, 90), (125, 255, 255)),       # Cyan / Blue
        ("person", 0, (42, 110, 90), (85, 255, 255)),     # Emerald / Green
        ("truck", 7, (8, 120, 100), (28, 255, 255)),      # Amber / Orange
        ("bicycle", 1, (130, 95, 90), (170, 255, 255)),   # Violet / Magenta
    ]

    def detect(
        self,
        frame: np.ndarray,
        conf_threshold: float = 0.25,
        class_filter: Optional[Sequence[str]] = None,
    ) -> List[Dict[str, Any]]:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        allowed = {c.lower() for c in class_filter} if class_filter else None
        results: List[Dict[str, Any]] = []

        h_frame, w_frame = frame.shape[:2]
        min_area = max(180, int(w_frame * h_frame * 0.0012))
        max_area = int(w_frame * h_frame * 0.25)

        for class_name, class_id, lower, upper in self.COLOR_PROFILES:
            if allowed and class_name not in allowed:
                continue
            mask = cv2.inRange(hsv, np.array(lower, dtype=np.uint8), np.array(upper, dtype=np.uint8))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < min_area or area > max_area:
                    continue
                x, y, w, h = cv2.boundingRect(cnt)
                if w < 12 or h < 12:
                    continue
                extent = area / float(w * h)
                score = float(np.clip(0.55 + 0.40 * extent, 0.35, 0.98))
                if score < conf_threshold:
                    continue
                results.append(
                    {
                        "bbox": [float(x), float(y), float(x + w), float(y + h)],
                        "score": round(score, 4),
                        "class_id": class_id,
                        "class_name": class_name,
                        "mask_polygon": None,
                    }
                )
        return results


class ModelManager:
    """Thread-safe lazy cache for Ultralytics YOLO11/YOLOv8 models."""

    def __init__(self, model_dir: Optional[Path] = None) -> None:
        cfg = get_config()
        self.model_dir = Path(model_dir or cfg.model_dir)
        self._lock = threading.Lock()
        self._cache: Dict[str, Any] = {}
        self._synthetic_detector = SyntheticObjectDetector()
        self._threads_configured = False

    def is_model_loaded(self, model_name: Optional[str] = None) -> bool:
        with self._lock:
            if model_name:
                return model_name in self._cache
            return len(self._cache) > 0

    def loaded_models(self) -> List[str]:
        with self._lock:
            return list(self._cache.keys())

    def _ensure_threads(self) -> None:
        if self._threads_configured:
            return
        cap = apply_thread_caps()
        try:
            import torch

            torch.set_num_threads(cap)
            if hasattr(torch, "set_num_interop_threads"):
                try:
                    torch.set_num_interop_threads(1)
                except RuntimeError:
                    pass
        except Exception:
            pass
        self._threads_configured = True

    def list_catalog(self) -> List[Dict[str, Any]]:
        self.model_dir.mkdir(parents=True, exist_ok=True)
        loaded = set(self.loaded_models())
        items: List[Dict[str, Any]] = []
        for entry in MODEL_CATALOG:
            local_path = self.model_dir / entry["id"]
            item = dict(entry)
            item["downloaded"] = local_path.exists()
            item["loaded"] = entry["id"] in loaded
            item["local_path"] = str(local_path) if local_path.exists() else None
            items.append(item)
        return items

    def load_model(self, model_name: str) -> Any:
        """Lazily load and cache an Ultralytics YOLO checkpoint on CPU (or CUDA if available)."""
        with self._lock:
            if model_name in self._cache:
                return self._cache[model_name]

            self._ensure_threads()
            self.model_dir.mkdir(parents=True, exist_ok=True)
            weight_path = Path(model_name)
            if not weight_path.is_absolute():
                candidate = self.model_dir / model_name
                weight_path = candidate if candidate.exists() else candidate

            logger.info("Lazy-loading YOLO model: %s", weight_path)
            from ultralytics import YOLO

            model = YOLO(str(weight_path))
            self._cache[model_name] = model
            return model

    def predict(
        self,
        frame: np.ndarray,
        model_name: Optional[str] = None,
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        imgsz: int = 416,
        class_filter: Optional[Sequence[str]] = None,
        backend: str = "auto",
    ) -> Dict[str, Any]:
        """Run detection, segmentation, or classification on a single BGR frame."""
        cfg = get_config()
        model_name = model_name or cfg.default_model
        meta = get_model_meta(model_name)
        task = meta["task"]
        t0 = time.perf_counter()

        if backend == "synthetic":
            dets = self._synthetic_detector.detect(
                frame, conf_threshold=conf_threshold, class_filter=class_filter
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "model_name": model_name,
                "task": "detect",
                "backend": "synthetic",
                "detections": dets,
                "classification": None,
                "inference_ms": round(elapsed_ms, 2),
                "warning": None,
            }

        warning: Optional[str] = None
        try:
            model = self.load_model(model_name)
            results = model.predict(
                source=frame,
                conf=conf_threshold,
                iou=iou_threshold,
                imgsz=imgsz,
                verbose=False,
                device="cpu",
            )
            result = results[0] if results else None
            detections: List[Dict[str, Any]] = []
            classification: Optional[Dict[str, Any]] = None
            allowed = {c.strip().lower() for c in class_filter if c.strip()} if class_filter else None

            if result is not None:
                names = getattr(result, "names", {}) or {}
                if task == "classify" and getattr(result, "probs", None) is not None:
                    probs = result.probs
                    top5_idx = list(probs.top5) if hasattr(probs, "top5") else [int(probs.top1)]
                    top5_conf = (
                        [float(c) for c in probs.top5conf.tolist()]
                        if hasattr(probs, "top5conf")
                        else [float(probs.top1conf)]
                    )
                    top_items = [
                        {
                            "class_id": int(idx),
                            "class_name": str(names.get(int(idx), f"class_{idx}")),
                            "score": round(score, 4),
                        }
                        for idx, score in zip(top5_idx, top5_conf)
                    ]
                    classification = {
                        "top1": top_items[0] if top_items else None,
                        "top5": top_items,
                    }
                elif getattr(result, "boxes", None) is not None and len(result.boxes) > 0:
                    boxes = result.boxes
                    xyxy = boxes.xyxy.cpu().numpy()
                    confs = boxes.conf.cpu().numpy()
                    clss = boxes.cls.cpu().numpy().astype(int)
                    masks_xy = None
                    if task == "segment" and getattr(result, "masks", None) is not None:
                        masks_xy = getattr(result.masks, "xy", None)

                    for i in range(len(xyxy)):
                        cls_id = int(clss[i])
                        cls_name = str(names.get(cls_id, f"class_{cls_id}"))
                        if allowed and cls_name.lower() not in allowed:
                            continue
                        poly = None
                        if masks_xy is not None and i < len(masks_xy):
                            pts = masks_xy[i]
                            if pts is not None and len(pts) >= 3:
                                # Downsample large contours to keep JSON payloads lean.
                                step = max(1, len(pts) // 32)
                                poly = [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in pts[::step]]
                        detections.append(
                            {
                                "bbox": [round(float(v), 2) for v in xyxy[i].tolist()],
                                "score": round(float(confs[i]), 4),
                                "class_id": cls_id,
                                "class_name": cls_name,
                                "mask_polygon": poly,
                            }
                        )

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "model_name": model_name,
                "task": task,
                "backend": "yolo",
                "detections": detections,
                "classification": classification,
                "inference_ms": round(elapsed_ms, 2),
                "warning": warning,
            }
        except Exception as exc:
            if backend == "yolo":
                raise
            warning = f"YOLO unavailable ({exc.__class__.__name__}); using lightweight OpenCV detector fallback."
            logger.warning("%s", warning)
            dets = self._synthetic_detector.detect(
                frame, conf_threshold=min(conf_threshold, 0.35), class_filter=class_filter
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "model_name": model_name,
                "task": "detect",
                "backend": "synthetic-fallback",
                "detections": dets,
                "classification": None,
                "inference_ms": round(elapsed_ms, 2),
                "warning": warning,
            }

    def benchmark_model(
        self,
        model_name: Optional[str] = None,
        imgsz: int = 416,
        iterations: int = 3,
        backend: str = "auto",
    ) -> Dict[str, Any]:
        """Run a lightweight CPU inference benchmark on a synthetic test frame."""
        cfg = get_config()
        model_name = model_name or cfg.default_model
        iterations = max(1, min(int(iterations), 10))
        frame = np.full((imgsz, imgsz, 3), 24, dtype=np.uint8)
        cv2.rectangle(frame, (40, 80), (140, 180), (220, 140, 40), -1)
        cv2.rectangle(frame, (220, 160), (290, 290), (80, 200, 90), -1)

        # Warm-up pass
        warm = self.predict(frame, model_name=model_name, imgsz=imgsz, backend=backend)
        latencies: List[float] = []
        for _ in range(iterations):
            res = self.predict(frame, model_name=model_name, imgsz=imgsz, backend=backend)
            latencies.append(float(res["inference_ms"]))

        avg_ms = float(np.mean(latencies)) if latencies else 0.0
        min_ms = float(np.min(latencies)) if latencies else 0.0
        max_ms = float(np.max(latencies)) if latencies else 0.0
        est_fps = (1000.0 / avg_ms) if avg_ms > 0 else 0.0

        return {
            "model_name": model_name,
            "backend": warm["backend"],
            "task": warm["task"],
            "imgsz": imgsz,
            "iterations": iterations,
            "avg_ms": round(avg_ms, 2),
            "min_ms": round(min_ms, 2),
            "max_ms": round(max_ms, 2),
            "estimated_fps": round(est_fps, 2),
            "warning": warm["warning"],
            "hardware": detect_hardware_profile(check_torch=False),
        }

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()
