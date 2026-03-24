from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np


class SyntheticScene:
    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.hand = np.array([width * 0.25, height * 0.7], dtype=float)
        self.target = np.array([width * 0.75, height * 0.35], dtype=float)
        self.step = 18.0

    def update(self, key: int) -> None:
        if key == ord("a"):
            self.hand[0] -= self.step
        elif key == ord("d"):
            self.hand[0] += self.step
        elif key == ord("w"):
            self.hand[1] -= self.step
        elif key == ord("s"):
            self.hand[1] += self.step
        elif key == ord("r"):
            self.target = np.array(
                [
                    np.random.uniform(self.width * 0.55, self.width * 0.9),
                    np.random.uniform(self.height * 0.15, self.height * 0.85),
                ],
                dtype=float,
            )

        self.hand[0] = np.clip(self.hand[0], 20, self.width - 20)
        self.hand[1] = np.clip(self.hand[1], 20, self.height - 20)

    def render(self) -> Tuple[np.ndarray, Tuple[int, int], Tuple[int, int]]:
        frame = np.full((self.height, self.width, 3), 30, dtype=np.uint8)
        hand_point = (int(self.hand[0]), int(self.hand[1]))
        target_point = (int(self.target[0]), int(self.target[1]))

        cv2.circle(frame, target_point, 28, (0, 0, 255), -1)
        cv2.putText(
            frame,
            "target object",
            (target_point[0] - 60, target_point[1] - 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (200, 200, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.circle(frame, hand_point, 18, (255, 255, 0), -1)
        cv2.putText(
            frame,
            "hand (WASD)",
            (hand_point[0] - 65, hand_point[1] + 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 200),
            1,
            cv2.LINE_AA,
        )

        return frame, hand_point, target_point
