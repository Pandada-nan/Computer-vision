from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Tuple

import cv2
import numpy as np


BBox = Tuple[int, int, int, int]


@dataclass
class Detection:
    label: str
    confidence: float
    bbox: BBox
    color: str = ""

    @property
    def center(self) -> Tuple[int, int]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) // 2, (y1 + y2) // 2)


def _load_class_names_file(path: Path) -> List[str]:
    text = path.read_text(encoding="utf-8")
    return [
        ln.strip().lower()
        for ln in text.splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]


# ---- Dominant color detection via HSV histogram ----
_COLOR_RANGES: list[tuple[str, tuple[int, int], tuple[int, int]]] = [
    ("beige", (8, 30), (30, 140)),
    ("orange", (8, 28), (80, 80)),
    ("red", (0, 8), (100, 80)),
    ("red", (165, 180), (100, 80)),
    ("yellow", (28, 38), (60, 60)),
    ("green", (38, 85), (40, 40)),
    ("blue", (85, 130), (40, 40)),
    ("purple", (130, 165), (40, 40)),
    ("pink", (0, 8), (30, 150)),
    ("pink", (165, 180), (30, 150)),
]

_COLOR_ZH = {
    "red": "红色",
    "orange": "橙色",
    "yellow": "黄色",
    "green": "绿色",
    "blue": "蓝色",
    "purple": "紫色",
    "pink": "粉色",
    "white": "白色",
    "black": "黑色",
    "gray": "灰色",
    "beige": "肉色",
}


def _analyze_colors(frame: np.ndarray, bbox: BBox) -> list[tuple[str, float]]:
    """Return [(color_name, ratio), ...] sorted by ratio descending."""
    x1, y1, x2, y2 = bbox
    h, w = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 - x1 < 5 or y2 - y1 < 5:
        return []

    roi = frame[y1:y2, x1:x2]
    rh, rw = roi.shape[:2]
    cx1, cy1 = int(rw * 0.2), int(rh * 0.2)
    cx2, cy2 = int(rw * 0.8), int(rh * 0.8)
    if cx2 - cx1 > 5 and cy2 - cy1 > 5:
        roi = roi[cy1:cy2, cx1:cx2]

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    pixels = hsv.reshape(-1, 3)
    total = len(pixels)
    if total == 0:
        return []
    h_vals = pixels[:, 0].astype(float)
    s_vals = pixels[:, 1].astype(float)
    v_vals = pixels[:, 2].astype(float)

    mean_s = float(np.mean(s_vals))
    mean_v = float(np.mean(v_vals))
    if mean_s < 30:
        if mean_v > 180:
            return [("white", 1.0)]
        if mean_v < 60:
            return [("black", 1.0)]
        return [("gray", 1.0)]

    counts: dict[str, int] = {}
    for name, (h_lo, h_hi), (s_min, v_min) in _COLOR_RANGES:
        mask = (h_vals >= h_lo) & (h_vals < h_hi) & (s_vals >= s_min) & (v_vals >= v_min)
        c = int(np.sum(mask))
        counts[name] = counts.get(name, 0) + c

    if not counts or max(counts.values()) < total * 0.08:
        return [("gray", 1.0)]

    ranked = sorted(counts.items(), key=lambda x: x[1], reverse=True)
    return [(name, cnt / total) for name, cnt in ranked if cnt > 0]


def dominant_color(frame: np.ndarray, bbox: BBox) -> str:
    """Return color string: single color or mixed (e.g. 'pink+green')."""
    ranked = _analyze_colors(frame, bbox)
    if not ranked:
        return ""
    top = ranked[0]
    if len(ranked) >= 2:
        second = ranked[1]
        if second[1] > 0.20 and second[1] > top[1] * 0.35:
            return f"{top[0]}+{second[0]}"
    return top[0]


class YOLOObjectDetector:
    """
    Single object detector: Ultralytics PyTorch (.pt).
    Labubu / custom toys: add a class in your dataset, train, then use names that
    match this label (e.g. labubu). See docs/LABUBU_YOLO.md.
    """

    def __init__(
        self,
        target_label: str,
        conf_threshold: float = 0.3,
        model_path: str = "yolov8n.pt",
        target_labels: Optional[List[str]] = None,
        iou_threshold: float = 0.5,
        class_names_file: Optional[str] = None,
    ) -> None:
        path = Path(model_path)
        if not path.is_file():
            raise RuntimeError(f"Model not found: {path.resolve()}")

        self.target_label = target_label.strip().lower()
        self.target_labels = [x.strip().lower() for x in (target_labels or []) if x.strip()]
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self._suffix = path.suffix.lower()
        self._names_from_file: Optional[List[str]] = None
        if class_names_file:
            np = Path(class_names_file)
            if np.is_file():
                self._names_from_file = _load_class_names_file(np)

        self.model: Any = None
        self._pt_names: Any = None

        if self._suffix == ".onnx":
            raise RuntimeError(
                "本仓库已移除 ONNX YOLO 后端；请使用 .pt 权重，或从备份恢复 demo/onnx_yolov8/。"
            )
        try:
            from ultralytics import YOLO  # type: ignore
        except ImportError as exc:
            raise RuntimeError("pip install ultralytics") from exc
        self.model = YOLO(str(path))
        self._pt_names = self.model.names

    def set_target_label(self, label: str) -> None:
        self.target_label = label.strip().lower()
        self.target_labels = []

    def set_target_labels(self, labels: List[str]) -> None:
        self.target_labels = [x.strip().lower() for x in labels if x.strip()]
        if self.target_labels:
            self.target_label = self.target_labels[0]

    def detect(self, frame: np.ndarray) -> Optional[Detection]:
        all_items = self.detect_all(frame)
        if not all_items:
            return None
        return max(all_items, key=lambda x: x.confidence)

    def detect_all(self, frame: np.ndarray) -> List[Detection]:
        return self._detect_all_pt(frame)

    def _detect_all_pt(self, frame: np.ndarray) -> List[Detection]:
        results = self.model.predict(frame, conf=self.conf_threshold, verbose=False)
        if not results:
            return []
        result = results[0]
        if result.boxes is None or len(result.boxes) == 0:
            return []

        names = self._pt_names
        detections: List[Detection] = []

        for box in result.boxes:
            cls_id = int(box.cls[0].item())
            confidence = float(box.conf[0].item())
            if isinstance(names, dict):
                label = str(names.get(cls_id, cls_id)).lower()
            else:
                label = str(names[cls_id]).lower()

            if self.target_labels:
                if label not in self.target_labels:
                    continue
            elif self.target_label not in ("any", "*") and label != self.target_label:
                continue

            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            detections.append(Detection(label=label, confidence=confidence, bbox=(x1, y1, x2, y2)))
        return detections
