from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np


@dataclass
class HandState:
    index_tip: Tuple[int, int]
    bbox: Tuple[int, int, int, int]
    confidence: float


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

        if not hasattr(mp, "solutions"):
            raise RuntimeError(
                "Installed mediapipe package does not provide Hands API "
                "(mp.solutions). Please install a compatible mediapipe release."
            )

        self.mp = mp
        self.hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=max_num_hands,
            model_complexity=0,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def detect(self, frame: np.ndarray) -> Optional[HandState]:
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self.hands.process(frame_rgb)
        if not result.multi_hand_landmarks:
            return None

        hand_landmarks = result.multi_hand_landmarks[0]
        h, w = frame.shape[:2]

        xs = [int(lm.x * w) for lm in hand_landmarks.landmark]
        ys = [int(lm.y * h) for lm in hand_landmarks.landmark]

        tip_idx = self.mp.solutions.hands.HandLandmark.INDEX_FINGER_TIP
        tip = hand_landmarks.landmark[tip_idx]
        tip_x = int(tip.x * w)
        tip_y = int(tip.y * h)

        pad = 10
        x1 = max(0, min(xs) - pad)
        y1 = max(0, min(ys) - pad)
        x2 = min(w - 1, max(xs) + pad)
        y2 = min(h - 1, max(ys) + pad)

        confidence = 1.0
        if result.multi_handedness:
            confidence = float(result.multi_handedness[0].classification[0].score)

        return HandState(index_tip=(tip_x, tip_y), bbox=(x1, y1, x2, y2), confidence=confidence)

    def close(self) -> None:
        self.hands.close()
