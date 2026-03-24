from dataclasses import dataclass


@dataclass
class DemoConfig:
    frame_width: int = 960
    frame_height: int = 540
    x_deadzone_px: int = 45
    y_deadzone_px: int = 35
    reach_distance_px: int = 130
    grasp_distance_px: int = 70
    speech_cooldown_s: float = 1.0
    min_contour_area: int = 1200
