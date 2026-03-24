from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class GuidanceOutput:
    text: str
    distance_px: Optional[float]


class GuidanceEngine:
    def __init__(
        self,
        x_deadzone_px: int,
        y_deadzone_px: int,
        reach_distance_px: int,
        grasp_distance_px: int,
        language: str = "en",
    ) -> None:
        self.x_deadzone_px = x_deadzone_px
        self.y_deadzone_px = y_deadzone_px
        self.reach_distance_px = reach_distance_px
        self.grasp_distance_px = grasp_distance_px
        self.language = language.lower()

    def _msg(self, key: str, **kwargs: str) -> str:
        zh = {
            "search_object": "正在搜索目标物体。",
            "search_hand": "未检测到你的手，请把手移到镜头中。",
            "stop_grasp": "停止，目标已在可触达范围，请合拢手。",
            "aligned_forward": "对齐良好，请缓慢向前。",
            "hold_steady": "保持当前位置。",
            "please_one": "请{c1}。",
            "please_two": "请先{c1}，再{c2}。",
            "near_target_suffix": " 你已经接近目标。",
            "move_right": "向右移动",
            "move_left": "向左移动",
            "move_down": "向下移动",
            "move_up": "向上移动",
        }
        en = {
            "search_object": "Searching for target object.",
            "search_hand": "I cannot see your hand. Move your hand into view.",
            "stop_grasp": "Stop. Target within reach. Close your hand.",
            "aligned_forward": "Good alignment. Move forward slowly.",
            "hold_steady": "Hold steady.",
            "please_one": "Please {c1}.",
            "please_two": "Please {c1}, then {c2}.",
            "near_target_suffix": " You are near the target.",
            "move_right": "move right",
            "move_left": "move left",
            "move_down": "move down",
            "move_up": "move up",
        }
        table = zh if self.language.startswith("zh") else en
        return table[key].format(**kwargs)

    def generate(
        self,
        hand_point: Optional[Tuple[int, int]],
        object_point: Optional[Tuple[int, int]],
    ) -> GuidanceOutput:
        if object_point is None:
            return GuidanceOutput(self._msg("search_object"), None)
        if hand_point is None:
            return GuidanceOutput(self._msg("search_hand"), None)

        dx = object_point[0] - hand_point[0]
        dy = object_point[1] - hand_point[1]
        distance = math.hypot(dx, dy)

        if distance <= self.grasp_distance_px:
            return GuidanceOutput(self._msg("stop_grasp"), distance)

        if abs(dx) <= self.x_deadzone_px and abs(dy) <= self.y_deadzone_px:
            return GuidanceOutput(self._msg("aligned_forward"), distance)

        commands = []
        if abs(dx) > self.x_deadzone_px:
            commands.append(self._msg("move_right") if dx > 0 else self._msg("move_left"))
        if abs(dy) > self.y_deadzone_px:
            commands.append(self._msg("move_down") if dy > 0 else self._msg("move_up"))

        if not commands:
            text = self._msg("hold_steady")
        elif len(commands) == 1:
            text = self._msg("please_one", c1=commands[0])
        else:
            text = self._msg("please_two", c1=commands[0], c2=commands[1])

        if distance <= self.reach_distance_px:
            text += self._msg("near_target_suffix")

        return GuidanceOutput(text, distance)
