from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np


BBox = Tuple[int, int, int, int]


def _bbox_iou(a: BBox, b: BBox) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    aa = max(1, (ax2 - ax1) * (ay2 - ay1))
    ba = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / float(aa + ba - inter)


def _nms_detections_by_iou(
    dets: List[Detection],
    iou_thresh: float = 0.32,
) -> List[Detection]:
    """ORB 模板同一物体多匹配时只保留置信度最高的一框。"""
    if len(dets) <= 1:
        return dets
    items = sorted(dets, key=lambda x: -x.confidence)
    kept: List[Detection] = []
    while items:
        best = items.pop(0)
        kept.append(best)
        items = [d for d in items if _bbox_iou(best.bbox, d.bbox) < iou_thresh]
    return kept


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


# ---- Dominant color detection via HSV histogram ----
_COLOR_RANGES: list[tuple[str, tuple[int, int], tuple[int, int]]] = [
    # (name, (h_low, h_high), (s_min, v_min))
    # Skin/beige tones: low saturation warm hues
    ("beige",  (8, 30),    (30, 140)),
    # Orange: widened range to catch warm tones from low-res cameras
    ("orange", (8, 28),    (80, 80)),
    # Red: only strong red hues
    ("red",    (0, 8),     (100, 80)),
    ("red",    (165, 180), (100, 80)),
    ("yellow", (28, 38),   (60, 60)),
    ("green",  (38, 85),   (40, 40)),
    ("blue",   (85, 130),  (40, 40)),
    ("purple", (130, 165), (40, 40)),
    ("pink",   (0, 8),     (30, 150)),
    ("pink",   (165, 180), (30, 150)),
]

_COLOR_ZH = {
    "red": "红色", "orange": "橙色", "yellow": "黄色",
    "green": "绿色", "blue": "蓝色", "purple": "紫色",
    "pink": "粉色", "white": "白色", "black": "黑色",
    "gray": "灰色", "beige": "肉色",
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
        # Report mixed color when 2nd color is significant (>20% of pixels
        # AND at least 35% of the top color's count)
        if second[1] > 0.20 and second[1] > top[1] * 0.35:
            return f"{top[0]}+{second[0]}"
    return top[0]


class ColorObjectDetector:
    """
    Lightweight detector for an object marked by a red color cue.
    Useful for a first demo when model files are not available.
    """

    def __init__(self, min_contour_area: int = 1200, label: str = "target") -> None:
        self.min_contour_area = min_contour_area
        self.label = label

    def set_target_label(self, label: str) -> None:
        self.label = label

    def detect(self, frame: np.ndarray) -> Optional[Detection]:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # Red wraps around the hue boundary in HSV, so we use two ranges.
        lower_red_1 = np.array([0, 120, 70], dtype=np.uint8)
        upper_red_1 = np.array([10, 255, 255], dtype=np.uint8)
        lower_red_2 = np.array([170, 120, 70], dtype=np.uint8)
        upper_red_2 = np.array([180, 255, 255], dtype=np.uint8)

        mask_1 = cv2.inRange(hsv, lower_red_1, upper_red_1)
        mask_2 = cv2.inRange(hsv, lower_red_2, upper_red_2)
        mask = cv2.bitwise_or(mask_1, mask_2)

        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)
        if area < self.min_contour_area:
            return None

        x, y, w, h = cv2.boundingRect(largest)
        frame_area = frame.shape[0] * frame.shape[1]
        confidence = min(1.0, float(area) / max(1, frame_area / 8))
        return Detection(label=self.label, confidence=confidence, bbox=(x, y, x + w, y + h))


class YOLOObjectDetector:
    """
    Optional detector based on Ultralytics YOLO.
    Use this for object-category detection (bottle/cup/phone, etc.).
    """

    def __init__(
        self,
        target_label: str,
        conf_threshold: float = 0.3,
        model_name: str = "yolov8n.pt",
        target_labels: Optional[List[str]] = None,
    ) -> None:
        try:
            from ultralytics import YOLO  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "ultralytics is not installed. Run: pip install ultralytics"
            ) from exc

        self.model = YOLO(model_name)
        self.target_label = target_label.strip().lower()
        self.target_labels = [x.strip().lower() for x in (target_labels or []) if x.strip()]
        self.conf_threshold = conf_threshold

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
        results = self.model.predict(frame, conf=self.conf_threshold, verbose=False)
        if not results:
            return []

        result = results[0]
        if result.boxes is None or len(result.boxes) == 0:
            return []

        names = result.names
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
            current = Detection(label=label, confidence=confidence, bbox=(x1, y1, x2, y2))
            detections.append(current)

        return detections


class TemplateObjectDetector:
    """
    Reference-image detector based on ORB feature matching.
    Suitable for user-specific objects (e.g., Labubu dolls) that are
    not reliable in generic object categories.

    Directory layout supported:
      reference_images/          ← flat mode (all images share one label)
        img1.jpg
      reference_images/          ← subfolder mode (label = folder name)
        labubu/
          img1.jpg
        coke/
          img1.jpg
    """

    def __init__(
        self,
        reference_dir: str,
        label: str = "custom_object",
        min_inliers: int = 12,
    ) -> None:
        self.label = label
        self.min_inliers = min_inliers
        self.orb = cv2.ORB_create(nfeatures=3000)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self.templates = self._load_templates(reference_dir)
        if not self.templates:
            raise RuntimeError(
                f"No valid reference images found in: {reference_dir}. "
                "Put at least 1 jpg/png image there (or use subfolders)."
            )
        loaded_labels = set(t["label"] for t in self.templates)
        print(f"[Template] Loaded {len(self.templates)} reference image(s) for: {', '.join(sorted(loaded_labels))}")

    def set_target_label(self, label: str) -> None:
        self.label = label

    @staticmethod
    def _image_patterns() -> list[str]:
        return ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"]

    def _scan_images(self, directory: Path, label: str) -> List[dict]:
        files: List[Path] = []
        for p in self._image_patterns():
            files.extend(sorted(directory.glob(p)))
        templates: List[dict] = []
        for f in files:
            img = cv2.imread(str(f))
            if img is None:
                continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            kps, desc = self.orb.detectAndCompute(gray, None)
            if desc is None or len(kps) < 5:
                continue
            h, w = gray.shape[:2]
            corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
            templates.append(
                {
                    "name": f.stem,
                    "label": label,
                    "kps": kps,
                    "desc": desc,
                    "corners": corners,
                }
            )
        return templates

    def _load_templates(self, reference_dir: str) -> List[dict]:
        root = Path(reference_dir)
        if not root.exists():
            raise RuntimeError(f"Reference directory does not exist: {reference_dir}")

        subdirs = [d for d in sorted(root.iterdir()) if d.is_dir()]
        templates: List[dict] = []

        if subdirs:
            for sub in subdirs:
                sub_label = sub.name.lower()
                templates.extend(self._scan_images(sub, sub_label))

        root_images = self._scan_images(root, self.label)
        templates.extend(root_images)

        return templates

    def detect(self, frame: np.ndarray) -> Optional[Detection]:
        all_items = self.detect_all(frame)
        if not all_items:
            return None
        return max(all_items, key=lambda x: x.confidence)

    def detect_all(self, frame: np.ndarray) -> List[Detection]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        frame_kps, frame_desc = self.orb.detectAndCompute(gray, None)
        if frame_desc is None or len(frame_kps) < 5:
            return []

        found: List[Detection] = []
        frame_h, frame_w = frame.shape[:2]

        for tpl in self.templates:
            knn_matches = self.matcher.knnMatch(tpl["desc"], frame_desc, k=2)
            good_matches = []
            for pair in knn_matches:
                if len(pair) < 2:
                    continue
                m, n = pair
                if m.distance < 0.74 * n.distance:
                    good_matches.append(m)

            if len(good_matches) < self.min_inliers:
                continue

            src_pts = np.float32([tpl["kps"][m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
            dst_pts = np.float32([frame_kps[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

            homography, inlier_mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
            if homography is None or inlier_mask is None:
                # Fallback: use matched keypoint cloud bbox to keep recall in low-texture scenes.
                inliers = len(good_matches)
                if inliers < self.min_inliers:
                    continue
                matched = dst_pts.reshape(-1, 2)
                x_vals = matched[:, 0]
                y_vals = matched[:, 1]
            else:
                inliers = int(inlier_mask.ravel().sum())
                if inliers < self.min_inliers:
                    continue
                projected = cv2.perspectiveTransform(tpl["corners"], homography).reshape(-1, 2)
                x_vals = projected[:, 0]
                y_vals = projected[:, 1]

            x1 = int(np.clip(np.min(x_vals), 0, frame_w - 1))
            y1 = int(np.clip(np.min(y_vals), 0, frame_h - 1))
            x2 = int(np.clip(np.max(x_vals), 0, frame_w - 1))
            y2 = int(np.clip(np.max(y_vals), 0, frame_h - 1))

            if x2 - x1 < 15 or y2 - y1 < 15:
                continue

            confidence = min(1.0, inliers / 60.0)
            candidate = Detection(
                label=tpl.get("label", self.label),
                confidence=confidence,
                bbox=(x1, y1, x2, y2),
            )
            found.append(candidate)

        return _nms_detections_by_iou(found, iou_thresh=0.32)
