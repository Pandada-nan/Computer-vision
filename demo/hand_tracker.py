from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

# 官方 float16 模型（Tasks API 需要独立 .task 文件）
_HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)


@dataclass
class HandState:
    index_tip: Tuple[int, int]
    bbox: Tuple[int, int, int, int]
    confidence: float


def _model_path() -> Path:
    return Path(__file__).resolve().parent / "models" / "hand_landmarker.task"


def _ensure_task_model() -> Path:
    path = _model_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.stat().st_size > 10_000:
        return path
    try:
        print(f"[HandTracker] 下载手部模型到 {path} …")
        urllib.request.urlretrieve(_HAND_LANDMARKER_URL, path)  # noqa: S310
    except OSError as exc:
        raise RuntimeError(
            f"无法下载手部模型: {_HAND_LANDMARKER_URL}\n"
            f"请手动下载后保存为: {path}\n原因: {exc}"
        ) from exc
    if not path.is_file() or path.stat().st_size < 10_000:
        raise RuntimeError(f"手部模型文件无效或过小: {path}")
    return path


class _SolutionsHandsBackend:
    """旧版 mediapipe（含 mp.solutions）。"""

    def __init__(
        self,
        max_num_hands: int,
        min_detection_confidence: float,
        min_tracking_confidence: float,
    ) -> None:
        import mediapipe as mp  # type: ignore

        self._mp = mp
        self.hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=max_num_hands,
            model_complexity=0,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def process(self, frame_rgb: np.ndarray) -> tuple[Optional[object], Optional[object]]:
        r = self.hands.process(frame_rgb)
        if not r.multi_hand_landmarks:
            return None, None
        return r.multi_hand_landmarks[0], r.multi_handedness

    def tip_index(self) -> int:
        return int(self._mp.solutions.hands.HandLandmark.INDEX_FINGER_TIP)

    def close(self) -> None:
        self.hands.close()


class _TasksHandBackend:
    """mediapipe>=0.10.30 常见构建：仅提供 tasks API。"""

    def __init__(
        self,
        max_num_hands: int,
        min_detection_confidence: float,
        min_tracking_confidence: float,
    ) -> None:
        import mediapipe as mp  # type: ignore
        from mediapipe.tasks.python import vision  # type: ignore
        from mediapipe.tasks.python.core import base_options  # type: ignore
        from mediapipe.tasks.python.vision import hand_landmarker as _hl  # type: ignore

        model = str(_ensure_task_model())
        opts = vision.HandLandmarkerOptions(
            base_options=base_options.BaseOptions(model_asset_path=model),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=max_num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._mp = mp
        self._landmarker = vision.HandLandmarker.create_from_options(opts)
        self._tip_idx = int(_hl.HandLandmark.INDEX_FINGER_TIP)
        self._ts_ms = 0

    def process(self, frame_rgb: np.ndarray) -> tuple[Optional[object], Optional[object]]:
        self._ts_ms += 33
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=frame_rgb)
        result = self._landmarker.detect_for_video(mp_image, self._ts_ms)
        if not result.hand_landmarks:
            return None, None
        # handedness: List[List[Category]]，与旧版 multi_handedness 列表元素类似用法
        hlist = result.handedness[0] if result.handedness else None
        return result.hand_landmarks[0], hlist

    def tip_index(self) -> int:
        return self._tip_idx

    def close(self) -> None:
        self._landmarker.close()


class MediaPipeHandTracker:
    def __init__(
        self,
        max_num_hands: int = 1,
        min_detection_confidence: float = 0.35,
        min_tracking_confidence: float = 0.35,
    ) -> None:
        try:
            import mediapipe as mp  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "mediapipe is not installed. Run: pip install mediapipe"
            ) from exc

        if hasattr(mp, "solutions"):
            self._backend: _SolutionsHandsBackend | _TasksHandBackend = _SolutionsHandsBackend(
                max_num_hands=max_num_hands,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
        else:
            self._backend = _TasksHandBackend(
                max_num_hands=max_num_hands,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )

    def detect(self, frame: np.ndarray) -> Optional[HandState]:
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        hand_landmarks, handedness = self._backend.process(frame_rgb)
        if hand_landmarks is None:
            return None

        h, w = frame.shape[:2]
        xs = [int(lm.x * w) for lm in hand_landmarks]
        ys = [int(lm.y * h) for lm in hand_landmarks]

        tip_idx = self._backend.tip_index()
        tip = hand_landmarks[tip_idx]
        tip_x = int(tip.x * w)
        tip_y = int(tip.y * h)

        pad = 10
        x1 = max(0, min(xs) - pad)
        y1 = max(0, min(ys) - pad)
        x2 = min(w - 1, max(xs) + pad)
        y2 = min(h - 1, max(ys) + pad)

        confidence = 1.0
        if handedness is not None and len(handedness) > 0:
            first = handedness[0]
            try:
                if hasattr(first, "classification") and first.classification:
                    confidence = float(first.classification[0].score)
                else:
                    confidence = float(first.score)
            except (TypeError, IndexError, AttributeError, ValueError):
                pass

        return HandState(index_tip=(tip_x, tip_y), bbox=(x1, y1, x2, y2), confidence=confidence)

    def close(self) -> None:
        self._backend.close()
