from __future__ import annotations

import argparse
import csv
import math
import re
import time
from pathlib import Path
from typing import Any, Optional

import cv2

from config import DemoConfig
from detectors import ColorObjectDetector, Detection, TemplateObjectDetector, YOLOObjectDetector, dominant_color, _COLOR_ZH
from guidance import GuidanceEngine
from hand_tracker import HandState, MediaPipeHandTracker
from speech import SpeechEngine
from synthetic_scene import SyntheticScene
from voice_commands import VoiceAction, VoiceCommandListener
from voice_engine import VoiceInteractionEngine

FLIP_OPTIONS = ["none", "horizontal", "vertical", "both"]
ROTATE_OPTIONS = ["0", "90", "180", "270"]
PTT_OPTIONS = ["off", "hold", "toggle"]
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Interactive vision-assisted object grasping demo."
    )
    parser.add_argument(
        "--mode",
        choices=["webcam", "synthetic"],
        default="synthetic",
        help="webcam: real camera + CV pipeline, synthetic: keyboard-driven mock scene",
    )
    parser.add_argument(
        "--detector",
        choices=["color", "yolo", "template"],
        default="color",
        help="Object detector type used in webcam mode.",
    )
    parser.add_argument("--target-label", default="bottle", help="Target label for YOLO detector.")
    parser.add_argument(
        "--target-labels",
        default="",
        help="Optional comma-separated YOLO labels (e.g., bottle,can,cup).",
    )
    parser.add_argument(
        "--reference-dir",
        default="demo/reference_images",
        help="Reference image folder for template detector.",
    )
    parser.add_argument("--camera-id", type=int, default=0, help="Camera index for webcam mode.")
    parser.add_argument(
        "--source-url",
        default="",
        help="Optional camera stream URL (e.g., http://phone-ip:4747/video).",
    )
    parser.add_argument(
        "--flip",
        choices=["none", "horizontal", "vertical", "both"],
        default="horizontal",
        help="Flip webcam frame direction. Default horizontal for front camera (mirror fix).",
    )
    parser.add_argument(
        "--perspective",
        choices=["self", "camera"],
        default="self",
        help="Voice left/right & clock: self=your body (facing webcam); camera=image pixels.",
    )
    parser.add_argument(
        "--rotate",
        choices=["0", "90", "180", "270"],
        default="0",
        help="Rotate webcam frame in degrees.",
    )
    parser.add_argument(
        "--lang",
        choices=["en", "zh", "auto"],
        default="en",
        help="Guidance and speech language. Use auto for bilingual replies.",
    )
    parser.add_argument("--no-speech", action="store_true", help="Disable text-to-speech guidance.")
    parser.add_argument(
        "--assistant-mode",
        action="store_true",
        help="Enable continuous scene Q&A (where/how-far/what-is-in-front).",
    )
    parser.add_argument(
        "--voice-control",
        action="store_true",
        help="Enable continuous voice commands (Vosk).",
    )
    parser.add_argument(
        "--vosk-model",
        default="",
        help="Path to local Vosk model folder for voice control.",
    )
    parser.add_argument(
        "--vosk-model-en",
        default="",
        help="Optional English Vosk model path for bilingual ASR.",
    )
    parser.add_argument(
        "--mic-device",
        type=int,
        default=-1,
        help="Microphone device index for voice control (-1 means default).",
    )
    parser.add_argument(
        "--wake-word",
        default="",
        help="Optional wake word for voice input, e.g., 助手.",
    )
    parser.add_argument(
        "--use-partial-asr",
        action="store_true",
        help="Enable partial ASR events (more responsive, more noise-sensitive).",
    )
    parser.add_argument(
        "--fixed-phrase-mode",
        action="store_true",
        help="Only accept fixed predefined voice phrases for higher robustness.",
    )
    parser.add_argument(
        "--classroom-mode",
        action="store_true",
        help="Classroom noise mode: wake-word opens a short listening window.",
    )
    parser.add_argument(
        "--wake-window",
        type=float,
        default=4.0,
        help="Listening window seconds after wake word in classroom mode.",
    )
    parser.add_argument(
        "--ptt-mode",
        choices=["off", "hold", "toggle"],
        default="off",
        help="Push-to-talk mode: off/hold/toggle.",
    )
    parser.add_argument(
        "--ptt-window",
        type=float,
        default=2.5,
        help="Hold-mode speak window seconds after pressing Space.",
    )
    parser.add_argument(
        "--log-file",
        default="demo/session_log.csv",
        help="CSV path for per-frame logs. Empty string disables logging.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Optional frame limit for quick tests (0 means unlimited).",
    )
    parser.add_argument(
        "--template-min-inliers",
        type=int,
        default=7,
        help="Template detector inlier threshold (lower = easier detect, more false positives).",
    )
    parser.add_argument(
        "--assistant-yolo-conf",
        type=float,
        default=0.25,
        help="YOLO confidence threshold used in assistant mode.",
    )
    parser.add_argument(
        "--memory-ttl",
        type=float,
        default=10.0,
        help="Short-term detection memory seconds for QnA stability (拉布布会按倍数自动延长).",
    )
    parser.add_argument(
        "--strict-realtime",
        action="store_true",
        help="Enable strict real-time behavior (lower memory, lower lag).",
    )
    return parser


def transform_frame(frame, flip: str, rotate: str):
    if flip == "horizontal":
        frame = cv2.flip(frame, 1)
    elif flip == "vertical":
        frame = cv2.flip(frame, 0)
    elif flip == "both":
        frame = cv2.flip(frame, -1)

    if rotate == "90":
        frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    elif rotate == "180":
        frame = cv2.rotate(frame, cv2.ROTATE_180)
    elif rotate == "270":
        frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame


def _cycle_option(options: list[str], current: str) -> str:
    try:
        idx = options.index(current)
    except ValueError:
        return options[0]
    return options[(idx + 1) % len(options)]


def _draw_webcam_controls(
    frame,
    flip: str,
    rotate: str,
    ptt_mode: str = "off",
    ptt_on: bool = True,
) -> dict[str, tuple[int, int, int, int]]:
    h, w = frame.shape[:2]
    bw, bh = 220, 34
    gap = 8
    x1 = max(10, w - bw - 12)
    y1 = 10

    rects = {
        "flip": (x1, y1, x1 + bw, y1 + bh),
        "rotate": (x1, y1 + bh + gap, x1 + bw, y1 + 2 * bh + gap),
        "ptt": (x1, y1 + 2 * (bh + gap), x1 + bw, y1 + 3 * bh + 2 * gap),
    }

    for _, (rx1, ry1, rx2, ry2) in rects.items():
        cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (45, 45, 45), -1)
        cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (180, 180, 180), 1)

    cv2.putText(
        frame,
        f"Flip: {flip} (click/F)",
        (rects["flip"][0] + 8, rects["flip"][1] + 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"Rotate: {rotate} (click/T)",
        (rects["rotate"][0] + 8, rects["rotate"][1] + 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    ptt_text = f"PTT: {ptt_mode} ({'on' if ptt_on else 'off'}) (click/P)"
    cv2.putText(
        frame,
        ptt_text,
        (rects["ptt"][0] + 8, rects["ptt"][1] + 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    return rects


def _make_mouse_callback(ui_state: dict[str, Any]):
    def _on_mouse(event, x, y, _flags, _userdata):
        if event != cv2.EVENT_LBUTTONDOWN:
            return

        rects = ui_state.get("rects", {})
        for name, (x1, y1, x2, y2) in rects.items():
            if x1 <= x <= x2 and y1 <= y <= y2:
                if name == "flip":
                    ui_state["flip"] = _cycle_option(FLIP_OPTIONS, ui_state["flip"])
                elif name == "rotate":
                    ui_state["rotate"] = _cycle_option(ROTATE_OPTIONS, ui_state["rotate"])
                elif name == "ptt":
                    ui_state["ptt_mode"] = _cycle_option(PTT_OPTIONS, ui_state["ptt_mode"])
                break

    return _on_mouse


_COLOR_ALIASES: dict[str, list[str]] = {
    "red": ["red", "红", "红色"],
    "orange": ["orange", "橙", "橙色", "橘色", "橘"],
    "yellow": ["yellow", "黄", "黄色"],
    "green": ["green", "绿", "绿色"],
    "blue": ["blue", "蓝", "蓝色"],
    "purple": ["purple", "紫", "紫色"],
    "pink": ["pink", "粉", "粉色", "粉红"],
    "white": ["white", "白", "白色"],
    "black": ["black", "黑", "黑色"],
    "beige": ["beige", "肉色", "肤色", "淡黄"],
}


def _phrase_in_utterance(raw_text: str, phrase: str) -> bool:
    """
    Match a color/object alias without English substring traps
    (e.g. 'can' in 'american', 'red' in 'scared'). Chinese uses compact substring.
    """
    pl = (phrase or "").strip()
    if not pl:
        return False
    tl = (raw_text or "").lower().strip()
    if not tl:
        return False
    if any("\u4e00" <= c <= "\u9fff" for c in pl):
        compact_t = re.sub(r"\s+", "", tl)
        compact_p = re.sub(r"\s+", "", pl.lower())
        return compact_p in compact_t
    escaped = re.escape(pl.lower())
    return bool(
        re.search(rf"(?<![a-z0-9]){escaped}(?![a-z0-9])", tl, re.IGNORECASE)
    )


def _color_from_text(text: str) -> str:
    tl = (text or "").lower().strip()
    if not tl:
        return ""
    compact = re.sub(r"\s+", "", tl)
    for color, words in _COLOR_ALIASES.items():
        for w in words:
            if any("\u4e00" <= c <= "\u9fff" for c in w):
                if w.lower().replace(" ", "") in compact:
                    return color
            elif _phrase_in_utterance(text, w):
                return color
    return ""


_OBJECT_ALIASES: dict[str, list[str]] = {
    "labubu": [
        "labubu",
        "labiubiu",
        "labubiu",
        "labuboo",
        "拉布布",
        "拉不不",
        "拉卜卜",
        "拉比比",
        "拉比布",
        "拉比优",
        "那布布",
        "拿布布",
        "呐布布",
        "哪布布",
        "啦布布",
        "辣布布",
        "蜡布布",
        "labu",
        "拉布",
        "布布",
    ],
    "coke": ["可口可乐", "可乐罐", "可乐瓶", "可乐", "cola", "coke"],
    "sprite": ["sprite", "雪碧", "雪壁", "雪比"],
    "fanta": [
        "fanta",
        "芬达",
        "分达",
        "粉达",
        "纷达",
        "丰达",
        "芬大",
        "分大",
    ],
    "bottle": ["bottle", "瓶子"],
    "can": ["can", "易拉罐", "罐子"],
    "cup": ["cup", "杯子"],
    "phone": ["phone", "手机", "电话"],
}

# Resolve longer / brand phrases before generic words (e.g. 可乐瓶 before 瓶子).
_OBJECT_ALIAS_KEYS_ORDER: list[str] = [
    "labubu",
    "coke",
    "sprite",
    "fanta",
    "bottle",
    "can",
    "cup",
    "phone",
]


def _canonical_object_from_text(text: str) -> str:
    if not (text or "").strip():
        return ""
    for key in _OBJECT_ALIAS_KEYS_ORDER:
        words = _OBJECT_ALIASES.get(key, [])
        for w in sorted(words, key=len, reverse=True):
            if _phrase_in_utterance(text, w):
                return key
    # ASR 偶发拆字：拉布 布 / 拉 布布
    compact = re.sub(r"[\s，。、；;]", "", (text or "").lower())
    if "labubu" in compact.replace(" ", "") or "lahbu" in compact:
        return "labubu"
    if re.search(r"拉\s*布\s*布|拉布\s*布", compact):
        return "labubu"
    return ""


def _infer_drink_from_det(det: Detection) -> str:
    """
    从标签 + dominant_color 推断罐装饮料，用于问答/导航时互斥（可乐≠芬达≠雪碧）。
    无法从颜色区分时返回 ""，交由标签或宽松规则处理。
    """
    low = det.label.lower()
    col = (det.color or "").lower()
    if "labubu" in low or "labubiu" in low or "labiubiu" in low:
        return ""
    if low == "fanta":
        return "fanta"
    if low == "sprite":
        return "sprite"
    if low == "coke":
        if "orange" in col and "red" not in col:
            return "fanta"
        if "+" in col and "orange" in col and "red" in col:
            return ""
        return "coke"
    if low not in {"bottle", "can", "cup"}:
        return ""

    pure_fanta = (
        ("orange" in col or "yellow" in col)
        and "green" not in col
        and "red" not in col
    )
    if pure_fanta:
        return "fanta"
    if "green" in col and not pure_fanta:
        return "sprite"
    if "red" in col:
        return "coke"
    return ""


def _rank_key_for_request(det: Detection, requested: str) -> tuple[float, float]:
    """
    Sort key: prefer higher color-consistent score, then raw detector confidence.
    Reduces picking the wrong can when several generic boxes pass the filter.
    """
    c = float(det.confidence)
    if not requested or requested not in {"coke", "sprite", "fanta"}:
        return (c, c)
    inf = _infer_drink_from_det(det)
    if inf == requested:
        return (c * 1.9, c)
    if inf != "":
        return (c * 0.035, c)
    col = (det.color or "").lower()
    adj = c
    if requested == "coke":
        if "orange" in col and "red" not in col:
            adj *= 0.12
        elif "green" in col and "orange" not in col and "red" not in col:
            adj *= 0.35
    elif requested == "sprite":
        if "orange" in col and "green" not in col:
            adj *= 0.12
        elif "red" in col and "green" not in col:
            adj *= 0.30
    elif requested == "fanta":
        if "green" in col and "orange" not in col:
            adj *= 0.12
        elif "red" in col and "orange" not in col:
            adj *= 0.35
    return (adj, c)


def _recent_seen_key(d: Detection) -> str:
    """
    短期记忆字典的键。
    拉布布只按「颜色摘要」分 key（不用画面网格）：网格会把轻微抖动当成新物体，
    短期记忆里堆十几条，画出来满屏框。
    两只同色拉布布会共享一条记忆（演示里请用「粉/蓝」等区分，或靠当前帧实时检测）。
    """
    low = d.label.lower()
    if "labubu" not in low and "labubiu" not in low and "labiubiu" not in low:
        return low
    col = (d.color or "unknown").lower().replace(" ", "")
    return f"labubu|{col}"


# 拉布布 ORB 易断帧、dominant_color 常抖动；记忆用「格子+主色」比纯颜色串稳定得多
_LABUBU_MEMORY_TTL_MULT = 2.5


def _memory_key_for_detection(
    d: Detection,
    frame_shape: Optional[tuple[int, int, int]],
) -> str:
    """
    短期记忆字典键：拉布布用画面格子 + 主色（split '+'），减少 pink / pink+red 互相抢槽导致「时有时无」。
    """
    if frame_shape is None or not _is_labubu_detection(d):
        return _recent_seen_key(d)
    fh, fw = frame_shape[0], frame_shape[1]
    g = max(52, min(fw, fh) // 7)
    cx, cy = d.center
    gx, gy = int(cx // g), int(cy // g)
    col = (d.color or "").strip().lower().replace(" ", "")
    if "+" in col:
        rough = col.split("+", 1)[0].strip() or "unk"
    else:
        rough = col or "unk"
    if rough in {"gray", "grey", "white", "black", "unknown", ""}:
        rough = "neutral"
    return f"labubu|{gx}_{gy}|{rough}"


def _effective_memory_ttl_for_detection(d: Detection, base_ttl: float) -> float:
    return base_ttl * _LABUBU_MEMORY_TTL_MULT if _is_labubu_detection(d) else base_ttl


def _holdover_labubu_from_memory(
    scene: list[Detection],
    recent_seen: dict[str, tuple[Detection, float]],
    now_ts: float,
    memory_ttl: float,
    frame_shape: tuple[int, int, int],
) -> list[Detection]:
    """
    当前帧 ORB 没检出拉布布时，用短期记忆里最近一帧的框顶住几帧，避免框和语音时有时无。
    """
    if any(_is_labubu_detection(d) for d in scene):
        return scene
    drinks = [d for d in scene if _is_drink_detection(d)]
    best: Optional[Detection] = None
    best_rank: Optional[tuple[float, float]] = None  # (ts, confidence) 优先最近一帧的位置
    cut = memory_ttl * _LABUBU_MEMORY_TTL_MULT
    for _k, (d, ts) in recent_seen.items():
        if not _is_labubu_detection(d):
            continue
        if now_ts - ts > cut:
            continue
        bad = False
        for dv in drinks:
            if _iou(d.bbox, dv.bbox) >= 0.14:
                bad = True
                break
            ex = _expand_bbox(dv.bbox, 0.30)
            if _point_inside_rect(d.center[0], d.center[1], ex):
                bad = True
                break
        if bad:
            continue
        rank = (ts, d.confidence)
        if best_rank is None or rank > best_rank:
            best, best_rank = d, rank
    if best is None:
        return scene
    ghost = Detection(
        best.label,
        max(0.07, min(0.95, best.confidence * 0.9)),
        best.bbox,
        best.color,
    )
    return list(scene) + [ghost]


def _pick_best_detection(
    dets: list[Detection],
    requested: str,
    *,
    requested_color: str = "",
    nav_point: Optional[tuple[int, int]] = None,
    frame_shape: Optional[tuple[int, int, int]] = None,
    labubu_where_query: bool = False,
) -> Detection:
    if not dets:
        raise ValueError("empty detection list")
    diag = 800.0
    if frame_shape is not None:
        diag = max(1.0, math.hypot(frame_shape[1], frame_shape[0]))

    if not requested:
        if nav_point is not None:
            return max(
                dets,
                key=lambda d: (
                    -math.hypot(d.center[0] - nav_point[0], d.center[1] - nav_point[1]),
                    d.confidence,
                ),
            )
        return max(dets, key=lambda d: d.confidence)

    def sort_key(d: Detection) -> tuple[float, float, float]:
        c = float(d.confidence)
        if requested in {"coke", "sprite", "fanta"}:
            adj, c0 = _rank_key_for_request(d, requested)
            if nav_point is not None:
                dist = math.hypot(d.center[0] - nav_point[0], d.center[1] - nav_point[1])
                nd = dist / diag
                return (adj, -nd, c0)
            return (adj, 0.0, c0)
        if requested == "labubu":
            col_d = (d.color or "").lower()
            rc = (requested_color or "").lower()
            if rc:
                if col_d and rc in col_d:
                    return (1e6 * c, 0.0, c)
                return (0.02 * c, 0.0, c)
            if nav_point is not None:
                dist = math.hypot(d.center[0] - nav_point[0], d.center[1] - nav_point[1])
                nd = dist / diag
                # 问「在哪」时以手为参考会误选「贴在手上的模板误检」；应优先选离手更远的那只（桌上真玩偶）
                if labubu_where_query:
                    return (c, nd, c)
                return (c, -nd, c)
            return (c, 0.0, c)
        if nav_point is not None:
            dist = math.hypot(d.center[0] - nav_point[0], d.center[1] - nav_point[1])
            nd = dist / diag
            return (c, -nd, c)
        return (c, 0.0, c)

    return max(dets, key=sort_key)


def _ego_adjust_point(
    point: tuple[int, int], frame_shape: tuple[int, int, int], perspective_self: bool,
) -> tuple[float, float]:
    """Map image coords to 'self' perspective (horizontal mirror around frame center)."""
    if not perspective_self:
        return float(point[0]), float(point[1])
    h, w = frame_shape[:2]
    cx = (w - 1) / 2.0
    return 2.0 * cx - float(point[0]), float(point[1])


def _clock_direction(
    point: tuple[int, int],
    frame_shape: tuple[int, int, int],
    language: str,
    perspective_self: bool = False,
) -> str:
    h, w = frame_shape[:2]
    cx, cy = w / 2.0, h / 2.0
    ex, ey = _ego_adjust_point(point, frame_shape, perspective_self)
    dx = ex - cx
    dy = cy - ey
    angle = (math.degrees(math.atan2(dx, dy)) + 360.0) % 360.0
    hour = int((angle + 15) // 30) % 12
    if hour == 0:
        hour = 12
    if language.startswith("zh"):
        return f"{hour}点钟方向"
    return f"{hour} o'clock"


def _left_right(
    point: tuple[int, int],
    frame_shape: tuple[int, int, int],
    language: str,
    perspective_self: bool = False,
) -> str:
    h, w = frame_shape[:2]
    cx = w / 2.0
    ex, _ = _ego_adjust_point(point, frame_shape, perspective_self)
    x = ex
    if abs(x - cx) < w * 0.08:
        return "正前方" if language.startswith("zh") else "front"
    if language.startswith("zh"):
        return "右侧" if x > cx else "左侧"
    return "right side" if x > cx else "left side"


def _left_right_hand_to_object(
    hand_center: tuple[int, int],
    obj_center: tuple[int, int],
    frame_shape: tuple[int, int, int],
    language: str,
    perspective_self: bool,
) -> str:
    """Left/right of the object relative to the user's hand (body-centric)."""
    h, w = frame_shape[:2]
    ex_h, _ = _ego_adjust_point(hand_center, frame_shape, perspective_self)
    ex_o, _ = _ego_adjust_point(obj_center, frame_shape, perspective_self)
    if abs(ex_o - ex_h) < w * 0.06:
        return "正对手心往前" if language.startswith("zh") else "straight ahead from your hand"
    if language.startswith("zh"):
        return "在你手的右侧" if ex_o > ex_h else "在你手的左侧"
    return "to the right of your hand" if ex_o > ex_h else "to the left of your hand"


def _clock_hand_to_object(
    hand_center: tuple[int, int],
    obj_center: tuple[int, int],
    frame_shape: tuple[int, int, int],
    language: str,
    perspective_self: bool,
) -> str:
    """Clock bearing from hand toward object (12 = from hand toward screen top / 远离身体方向)."""
    hx, hy = _ego_adjust_point(hand_center, frame_shape, perspective_self)
    ox, oy = _ego_adjust_point(obj_center, frame_shape, perspective_self)
    dx = ox - hx
    dy_north = -(oy - hy)
    angle = (math.degrees(math.atan2(dx, dy_north)) + 360.0) % 360.0
    hour = int((angle + 15) // 30) % 12
    if hour == 0:
        hour = 12
    if language.startswith("zh"):
        return f"{hour}点钟方向"
    return f"{hour} o'clock"


def _filter_false_positive_phones(
    detections: list[Detection], frame_shape: tuple[int, int, int],
) -> list[Detection]:
    """Drop YOLO false 'cell phone' on laptop screen etc. (huge bbox)."""
    h, w = frame_shape[:2]
    frame_area = max(1, w * h)
    out: list[Detection] = []
    for d in detections:
        lb = d.label.lower()
        x1, y1, x2, y2 = d.bbox
        ar = ((x2 - x1) * (y2 - y1)) / frame_area
        if ("phone" in lb or "手机" in lb) and ar > 0.022:
            continue
        out.append(d)
    return out


def _bbox_intersection_stats(
    a: tuple[int, int, int, int], b: tuple[int, int, int, int],
) -> tuple[int, float]:
    """Intersection area and intersection / min(box areas)."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    aa = max(1, (ax2 - ax1) * (ay2 - ay1))
    ba = max(1, (bx2 - bx1) * (by2 - by1))
    return inter, inter / min(aa, ba)


def _hand_grasp_touch_heuristic(
    detection: Detection,
    hand_bbox: Optional[tuple[int, int, int, int]],
    frame_shape: Optional[tuple[int, int, int]],
) -> bool:
    """
    握拳握住易拉罐时指尖常丢、手部框也可能断续；用手掌框与物体框的重叠做补充判断。
    仅用于「摸到的是不是 XXX」类确认，避免探索导航里误报。
    """
    if hand_bbox is None or frame_shape is None:
        return False
    hx1, hy1, hx2, hy2 = hand_bbox
    hand_area = max(1, (hx2 - hx1) * (hy2 - hy1))
    fh, fw = frame_shape[0], frame_shape[1]
    frame_area = max(1, fh * fw)
    hand_ratio = hand_area / frame_area
    if hand_ratio >= 0.48:
        return False
    x1, y1, x2, y2 = detection.bbox
    obj_area = max(1, (x2 - x1) * (y2 - y1))
    pad = int(0.12 * max(hx2 - hx1, hy2 - hy1, 1))
    inflated = (hx1 - pad, hy1 - pad, hx2 + pad, hy2 + pad)
    inter, _r = _bbox_intersection_stats(inflated, detection.bbox)
    if inter <= 0:
        return False
    overlap_obj = inter / obj_area
    overlap_hand = inter / hand_area
    if obj_area > hand_area * 2.1 and overlap_obj < 0.13:
        return False
    # 手明显包住/盖住物体一侧即可（比指尖规则松）
    return overlap_obj >= 0.035 and overlap_hand >= 0.055


def _index_tip_near_object_touch_qa(
    detection: Detection,
    hand_point: Optional[tuple[int, int]],
    frame_shape: Optional[tuple[int, int, int]],
) -> bool:
    """
    食指碰到罐身时，手掌框与罐的 IoU 常偏低；用「指尖落在扩大后的物体框内」作问答专用补充。
    """
    if hand_point is None or frame_shape is None:
        return False
    x1, y1, x2, y2 = detection.bbox
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    pad_x = int(bw * 0.28)
    pad_y = int(bh * 0.28)
    exp = (x1 - pad_x, y1 - pad_y, x2 + pad_x, y2 + pad_y)
    return _point_inside_rect(hand_point[0], hand_point[1], exp)


def _hand_touching_object(
    detection: Detection,
    hand_point: Optional[tuple[int, int]] = None,
    hand_bbox: Optional[tuple[int, int, int, int]] = None,
    frame_shape: Optional[tuple[int, int, int]] = None,
) -> bool:
    """
    2D overlap heuristic for 'touching'. Rejects common false positives when a finger
    is close to the camera and only *visually* covers the object (借位) without real contact.
    """
    x1, y1, x2, y2 = detection.bbox
    bw, bh = x2 - x1, y2 - y1
    obj_area = max(1, bw * bh)
    oc_x, oc_y = detection.center
    pad_loose_x, pad_loose_y = int(bw * 0.2), int(bh * 0.2)
    fh, fw = (frame_shape[0], frame_shape[1]) if frame_shape is not None else (1, 1)
    frame_area = max(1, fh * fw)
    diag = math.hypot(fw, fh)
    obj_ratio = obj_area / frame_area

    def _tip_aligned_with_object() -> bool:
        if hand_point is None:
            return True
        d = math.hypot(hand_point[0] - oc_x, hand_point[1] - oc_y)
        return d <= 0.125 * diag

    if hand_bbox is not None:
        hx1, hy1, hx2, hy2 = hand_bbox
        pad = int(0.15 * max(hx2 - hx1, hy2 - hy1, 1))
        inflated = (hx1 - pad, hy1 - pad, hx2 + pad, hy2 + pad)
        inter, rmin = _bbox_intersection_stats(inflated, detection.bbox)
        hand_area = max(1, (hx2 - hx1) * (hy2 - hy1))
        hand_ratio = hand_area / frame_area
        overlap_obj = inter / obj_area
        # 检测框比手大得多时，仅边缘与手重叠（拉布布框常画到桌面远处）不应算「摸到」
        if obj_area > hand_area * 2.05 and overlap_obj < 0.14:
            return False
        if obj_area > hand_area * 3.8 and overlap_obj < 0.20:
            return False

        base_ok = rmin >= 0.018 or inter >= max(280, int(0.010 * bw * bh))
        if not base_ok:
            pass
        else:
            # 大手在镜头前、物体较小/较远：多半是挡镜头借位，要求更高重叠 + 指尖对准物体中心
            suspicious = (hand_ratio >= 0.08 and obj_ratio <= 0.05) or hand_ratio >= 0.17
            if suspicious:
                if overlap_obj < 0.30:
                    return False
                if not _tip_aligned_with_object():
                    return False
            else:
                if overlap_obj < 0.055 and inter < 220:
                    return False
            return True

    if hand_point is not None:
        pad_tight_x, pad_tight_y = int(bw * 0.08), int(bh * 0.08)
        inside = (
            (x1 - pad_tight_x) <= hand_point[0] <= (x2 + pad_tight_x)
            and (y1 - pad_tight_y) <= hand_point[1] <= (y2 + pad_tight_y)
        )
        if not inside:
            return False
        if frame_shape is not None and obj_ratio < 0.018:
            d = math.hypot(hand_point[0] - oc_x, hand_point[1] - oc_y)
            if d > 0.065 * diag:
                return False
        return True
    return False


def _hand_reference_point(
    hand_point: Optional[tuple[int, int]],
    hand_bbox: Optional[tuple[int, int, int, int]],
) -> Optional[tuple[int, int]]:
    if hand_bbox is not None:
        x1, y1, x2, y2 = hand_bbox
        return ((x1 + x2) // 2, (y1 + y2) // 2)
    return hand_point


def _estimate_distance_m(
    detection: Detection,
    frame_shape: tuple[int, int, int],
    hand_point: Optional[tuple[int, int]] = None,
    hand_bbox: Optional[tuple[int, int, int, int]] = None,
) -> float:
    h, w = frame_shape[:2]
    x1, y1, x2, y2 = detection.bbox
    area = max(1, (x2 - x1) * (y2 - y1))
    ratio = area / max(1, (w * h))
    size_est = 0.20 / max(0.01, math.sqrt(ratio))
    size_est = max(0.05, min(2.5, size_est))

    ref = _hand_reference_point(hand_point, hand_bbox)
    if ref is not None:
        if _hand_touching_object(detection, hand_point, hand_bbox, frame_shape) or (
            hand_bbox is not None
            and _hand_grasp_touch_heuristic(detection, hand_bbox, frame_shape)
        ):
            return 0.0
        diag = math.hypot(w, h)
        dx = detection.center[0] - ref[0]
        dy = detection.center[1] - ref[1]
        px_dist = math.hypot(dx, dy)
        norm = px_dist / max(1, diag)
        hand_est = norm * 1.8
        hand_est = max(0.05, min(2.0, hand_est))
        weight = max(0.3, min(0.7, 1.0 - norm))
        return weight * hand_est + (1.0 - weight) * size_est

    return size_est


def _friendly_label(
    label: str,
    language: str,
    color: str = "",
    drink_hints: bool = False,
) -> str:
    low = label.lower()
    is_zh = language.startswith("zh")
    is_labubu = "labubu" in low or "labiubiu" in low or "labubiu" in low
    mapping_zh = {
        "bottle": "瓶子",
        "can": "易拉罐",
        "cup": "杯子",
        "cell phone": "手机",
        "phone": "手机",
        "coke": "可乐",
        "sprite": "雪碧",
        "fanta": "芬达",
    }
    mapping_en = {
        "coke": "Coke",
        "sprite": "Sprite",
        "fanta": "Fanta",
    }
    if is_labubu:
        base = "拉布布" if is_zh else "Lah-boo-boo"
    elif drink_hints and low == "coke":
        col = (color or "").lower()
        # 红橙混杂时不强行说成某一品牌，避免可乐/芬达认错
        if "+" in col and "orange" in col and "red" in col:
            base = "罐装饮料" if is_zh else "a canned drink"
        # 模板误把橙色芬达标成 coke
        elif "orange" in col and "red" not in col:
            base = "芬达" if is_zh else "Fanta"
        elif "red" in col:
            base = "可乐" if is_zh else "Coke"
        else:
            base = mapping_zh.get(low, label) if is_zh else mapping_en.get(low, label)
    elif drink_hints and low in {"bottle", "can", "cup"}:
        col = (color or "").lower()
        if "+" in col and "orange" in col and "red" in col:
            base = mapping_zh.get(low, label) if is_zh else mapping_en.get(low, label)
        elif "orange" in col:
            base = "芬达" if is_zh else "Fanta"
        # 橙色罐在 HSV 里常被归成 yellow；避免明明在问芬达却播报「瓶子」
        elif "yellow" in col and "green" not in col and "red" not in col:
            base = "芬达" if is_zh else "Fanta"
        elif "green" in col:
            base = "雪碧" if is_zh else "Sprite"
        elif "red" in col:
            base = "可乐" if is_zh else "Coke"
        else:
            base = mapping_zh.get(low, label) if is_zh else mapping_en.get(low, label)
    else:
        base = mapping_zh.get(low, label) if is_zh else mapping_en.get(low, label)

    # Only add color for Labubu (to distinguish different colored ones)
    if not is_labubu or not color or color in {"gray", "white", "black"}:
        return base
    if "+" in color:
        parts = color.split("+", 1)
        if is_zh:
            c1 = _COLOR_ZH.get(parts[0], parts[0])
            c2 = _COLOR_ZH.get(parts[1], parts[1])
            return f"{c1}{c2}混色的{base}"
        return f"{parts[0]} and {parts[1]} {base}"
    if is_zh:
        color_zh = _COLOR_ZH.get(color, color)
        return f"{color_zh}的{base}"
    return f"{color} {base}"


def _reply_spoken_label(
    det: Detection,
    requested: str,
    language: str,
    req_color: str,
    *,
    drink_hints: bool,
) -> str:
    """
    用户明确问「芬达/可乐/雪碧」且该框已通过匹配逻辑算作该饮料时，
    播报用品牌名，避免 YOLO 仍是 bottle、颜色串里又没有 orange 子串时念成「瓶子」。
    """
    if (
        drink_hints
        and requested in {"fanta", "coke", "sprite"}
        and _matches_requested_object(det, requested, req_color)
    ):
        is_zh = language.startswith("zh")
        if requested == "fanta":
            return "芬达" if is_zh else "Fanta"
        if requested == "coke":
            return "可乐" if is_zh else "Coke"
        return "雪碧" if is_zh else "Sprite"
    return _friendly_label(det.label, language, det.color, drink_hints=drink_hints)


def _matches_requested_object(
    det: Detection, requested: str, requested_color: str = "",
) -> bool:
    # 空字符串表示「未识别出物体名」：不得匹配全部检测，否则引导/选框会偏向高置信度的瓶子
    if not requested:
        return False
    label = det.label.lower()
    label_ok = False
    if requested == "labubu":
        label_ok = "labubu" in label
    elif requested in {"coke", "sprite", "fanta"}:
        col = (det.color or "").lower()
        inferred = _infer_drink_from_det(det)
        if inferred == requested:
            label_ok = True
        elif inferred != "":
            label_ok = False
        else:
            # 颜色串为空或说不清：只信已与 requested 一致的规范标签
            label_ok = label == requested
        # YOLO/模板错标修正（覆盖上面的 False）
        if requested == "sprite" and label == "coke" and "green" in col and "orange" not in col:
            label_ok = True
        if requested == "fanta" and label == "coke" and "orange" in col and "green" not in col:
            label_ok = True
        if requested == "coke" and label == "coke" and "orange" in col and "red" not in col:
            label_ok = False
        if requested == "coke" and label == "coke" and "+" in col and "orange" in col and "red" in col:
            label_ok = False
    else:
        label_ok = requested in label
    if not label_ok:
        return False
    if requested_color and det.color:
        # "pink+green" contains "pink", so substring match works for mixed colors
        if requested_color not in det.color:
            return False
    return True


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    """Intersection-over-Union of two bboxes."""
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter)


_GENERIC_LABELS = {"bottle", "can", "cup"}


def _is_labubu_detection(d: Detection) -> bool:
    x = d.label.lower()
    return "labubu" in x or "labubiu" in x or "labiubiu" in x


def _is_drink_detection(d: Detection) -> bool:
    return d.label.lower() in {"bottle", "can", "cup", "coke", "fanta", "sprite"}


def _bbox_area(b: tuple[int, int, int, int]) -> int:
    return max(1, (b[2] - b[0]) * (b[3] - b[1]))


def _labubu_bbox_too_large_to_suppress_drinks(
    lab_bbox: tuple[int, int, int, int],
    frame_shape: tuple[int, int, int],
    *,
    reference_drink_area: int = 0,
) -> bool:
    """
    ORB 模板常把拉布布框拉得巨大（盖住半张桌子）。此时与可乐/芬达的交集只是「同框」，
    不能当成「罐画在玩偶身上」或「YOLO 瓶是玩偶上的反光」，否则两罐会被整条链路删掉。
    """
    la = _bbox_area(lab_bbox)
    fh, fw = frame_shape[0], frame_shape[1]
    fa = max(1, fh * fw)
    if la > int(fa * 0.094):
        return True
    if reference_drink_area >= 900 and la > reference_drink_area * 10:
        return True
    return False


def _expand_bbox(b: tuple[int, int, int, int], frac: float) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = b
    w, h = x2 - x1, y2 - y1
    ax = int(w * frac)
    ay = int(h * frac)
    return (x1 - ax, y1 - ay, x2 + ax, y2 + ay)


def _point_inside_rect(px: int, py: int, bbox: tuple[int, int, int, int]) -> bool:
    x1, y1, x2, y2 = bbox
    return x1 <= px <= x2 and y1 <= py <= y2


def _filter_spurious_labubu_on_drinks(
    dets: list[Detection],
    frame_shape: tuple[int, int, int],
) -> list[Detection]:
    """
    模板在易拉罐上的误检：框往往和 YOLO 饮料只有轻微错位，IoU 很小、中心也不在罐矩形内，
    旧规则删不掉 → 合并后满屏 labubu。这里用「扩大饮料框 + 中心距 + 面积比」强滤。
    """
    drinks = [d for d in dets if _is_drink_detection(d)]
    if not drinks:
        return dets
    fh, fw = frame_shape[0], frame_shape[1]
    diag = max(1.0, math.hypot(fw, fh))
    frame_area = max(1, fh * fw)
    max_da = max((_bbox_area(dv.bbox) for dv in drinks), default=1)
    near_px = diag * 0.065
    out: list[Detection] = []
    for d in dets:
        if not _is_labubu_detection(d):
            out.append(d)
            continue
        cx, cy = d.center
        a_lab = _bbox_area(d.bbox)
        # 真玩偶通常比单罐大得多；勿当「罐边误检」删掉
        if a_lab >= max_da * 4.8 or a_lab >= int(frame_area * 0.013):
            out.append(d)
            continue
        drop = False
        for dv in drinks:
            iou_v = _iou(d.bbox, dv.bbox)
            if iou_v >= 0.02:
                drop = True
                break
            ex = _expand_bbox(dv.bbox, 0.28)
            if _point_inside_rect(cx, cy, ex):
                drop = True
                break
            a_d = _bbox_area(dv.bbox)
            # 贴在罐子旁的小模板框；真玩偶通常比单罐大得多且离罐更远
            dist_edge = math.hypot(
                max(dv.bbox[0] - cx, 0, cx - dv.bbox[2]),
                max(dv.bbox[1] - cy, 0, cy - dv.bbox[3]),
            )
            if dist_edge < near_px and a_lab <= a_d * 3.5:
                drop = True
                break
        if not drop:
            out.append(d)
    return out


def _dedupe_labubu_spatial(
    dets: list[Detection],
    frame_shape: tuple[int, int, int],
    *,
    drinks_present: bool,
) -> list[Detection]:
    """多个不重叠的误检拉布布：按置信度 + 中心距做 NMS，有饮料时最多保留 2 只。"""
    labu = [d for d in dets if _is_labubu_detection(d)]
    others = [d for d in dets if not _is_labubu_detection(d)]
    if len(labu) <= 1:
        return dets
    fh, fw = frame_shape[0], frame_shape[1]
    diag = max(1.0, math.hypot(fw, fh))
    min_d = diag * (0.175 if drinks_present else 0.13)
    labu.sort(key=lambda x: -x.confidence)
    kept: list[Detection] = []
    centers: list[tuple[int, int]] = []
    for d in labu:
        cx, cy = d.center
        if any(math.hypot(cx - kx, cy - ky) < min_d for kx, ky in centers):
            continue
        centers.append((cx, cy))
        kept.append(d)
    drink_n = sum(1 for d in dets if _is_drink_detection(d))
    max_keep = 1 if (drinks_present and drink_n >= 2) else (2 if drinks_present else 3)
    if len(kept) > max_keep:
        kept = kept[:max_keep]
    return others + kept


def _labubu_boxes_from(dets: list[Detection]) -> list[tuple[int, int, int, int]]:
    out: list[tuple[int, int, int, int]] = []
    for d in dets:
        lb = d.label.lower()
        if "labubu" in lb or "labubiu" in lb or "labiubiu" in lb:
            out.append(d.bbox)
    return out


def _genuine_labubu_boxes_for_yolo_suppression(
    dets: list[Detection],
    frame_shape: Optional[tuple[int, int, int]] = None,
) -> list[tuple[int, int, int, int]]:
    """
    只把「像真玩偶上的拉布布」用于压制 YOLO 假 bottle。
    若模板框与某个 bottle/can 高度重叠，多半是罐子上误检的拉布布——不能拿来删掉 YOLO 饮料框，
    否则可乐芬达会全没、只剩满屏 labubu。
    """
    generics = [d for d in dets if d.label.lower() in _GENERIC_LABELS]
    drink_areas = [_bbox_area(d.bbox) for d in dets if _is_drink_detection(d)]
    ref_da = max(drink_areas) if drink_areas else 0
    out: list[tuple[int, int, int, int]] = []
    for d in dets:
        if not _is_labubu_detection(d):
            continue
        if any(_iou(d.bbox, g.bbox) >= 0.18 for g in generics):
            continue
        if frame_shape is not None and _labubu_bbox_too_large_to_suppress_drinks(
            d.bbox, frame_shape, reference_drink_area=ref_da,
        ):
            continue
        out.append(d.bbox)
    return out


def _filter_yolo_generic_on_labubu(
    dets: list[Detection],
    frame_shape: Optional[tuple[int, int, int]] = None,
) -> list[Detection]:
    """
    YOLO 常把拉布布（衣服、腮红、塑料反光）误检为 bottle/can，再被颜色逻辑说成「红色可乐」。
    若该框与「真拉布布」区域高度重叠，则丢弃这条通用类检测。
    """
    labs = _genuine_labubu_boxes_for_yolo_suppression(dets, frame_shape)
    if not labs:
        return dets
    out: list[Detection] = []
    for d in dets:
        low = d.label.lower()
        if low not in _GENERIC_LABELS:
            out.append(d)
            continue
        drop = False
        for lb in labs:
            iou = _iou(d.bbox, lb)
            _inter, inter_over_min = _bbox_intersection_stats(d.bbox, lb)
            if iou >= 0.12 or inter_over_min >= 0.28:
                drop = True
                break
        if not drop:
            out.append(d)
    return out


def _labubu_bbox_likely_on_palm(
    d: Detection,
    hand_bbox: tuple[int, int, int, int],
    frame_shape: Optional[tuple[int, int, int]],
) -> bool:
    """
    ORB 常把手背/掌心（肉色+橙红）误检成拉布布；且框多在手掌区域内。
    用于「拉布布在哪」时避免把手当成目标，也减轻误报「摸到了」。
    """
    hx1, hy1, hx2, hy2 = hand_bbox
    hand_area = max(1, (hx2 - hx1) * (hy2 - hy1))
    la = _bbox_area(d.bbox)
    inter, _ = _bbox_intersection_stats(d.bbox, hand_bbox)
    overlap_lab = inter / la
    cx, cy = d.center
    inside = hx1 <= cx <= hx2 and hy1 <= cy <= hy2
    fh = frame_shape[0] if frame_shape else 480
    fw = frame_shape[1] if frame_shape else 640
    frame_area = max(1, fh * fw)
    # 极小置信 + 落在手上的模板框
    if d.confidence < 0.28 and inside and overlap_lab >= 0.12:
        return True
    if la <= int(hand_area * 1.05) and overlap_lab >= 0.26:
        return True
    # 整框约等于一只手掌大且几乎糊在手上 → 误检；真玩偶拿手里时框通常明显大于手
    if overlap_lab >= 0.48 and la <= int(hand_area * 1.28):
        return True
    col = (d.color or "").lower()
    skinish = (
        "beige" in col
        or ("orange" in col and "red" in col)
        or ("pink" in col and "red" in col)
    )
    if skinish and inside and overlap_lab >= 0.12 and la <= int(hand_area * 1.15):
        return True
    # 框面积接近整只手且中心在手心：几乎肯定是手
    if inside and la <= int(frame_area * 0.14) and la >= int(hand_area * 0.35):
        if overlap_lab >= 0.18:
            return True
    return False


def _filter_labubu_spurious_on_hand(
    dets: list[Detection],
    hand_bbox: Optional[tuple[int, int, int, int]],
    frame_shape: Optional[tuple[int, int, int]],
) -> list[Detection]:
    if hand_bbox is None or not dets:
        return dets
    return [
        d
        for d in dets
        if not (_is_labubu_detection(d) and _labubu_bbox_likely_on_palm(d, hand_bbox, frame_shape))
    ]


def _hand_arm_corridor_bbox(
    hand_bbox: tuple[int, int, int, int],
    frame_shape: tuple[int, int, int],
) -> tuple[int, int, int, int]:
    """从手部框向下延伸，覆盖常见「小臂在画面前方」区域（ORB 易把胳膊当拉布布）。"""
    hx1, hy1, hx2, hy2 = hand_bbox
    fh, fw = frame_shape[0], frame_shape[1]
    w = max(1, hx2 - hx1)
    h = max(1, hy2 - hy1)
    pad_x = int(max(w, h) * 0.52)
    ext_down = int(max(w, h) * 3.25)
    x1 = max(0, hx1 - pad_x)
    x2 = min(fw - 1, hx2 + pad_x)
    y1 = max(0, hy1 - int(h * 0.12))
    y2 = min(fh - 1, hy2 + ext_down)
    return (x1, y1, x2, y2)


def _labubu_likely_arm_or_skin_false_positive(
    d: Detection,
    frame_shape: tuple[int, int, int],
    hand_bbox: Optional[tuple[int, int, int, int]],
) -> bool:
    """
    前臂、袖子、肉色皮肤在斜拍/自拍角度下常被模板误成拉布布（与「角度+距离」强相关）。
    真玩偶框通常更接近方形、且少出现纯长条肉色。
    """
    if not _is_labubu_detection(d):
        return False
    x1, y1, x2, y2 = d.bbox
    w, hgt = max(1, x2 - x1), max(1, y2 - y1)
    ar = w / float(hgt)
    fh, fw = frame_shape[0], frame_shape[1]
    fa = max(1, fh * fw)
    area = w * hgt
    cy = (y1 + y2) / 2.0
    cx = (x1 + x2) / 2.0
    col = (d.color or "").lower()
    c = float(d.confidence)

    long_horizontal = ar >= 2.05
    long_vertical = ar <= 0.50
    elongated = long_horizontal or long_vertical
    skin_tone = "beige" in col
    warm_no_blue = (
        ("orange" in col or "pink" in col or "red" in col)
        and "blue" not in col
        and "green" not in col
    )

    # 肉色/肉色主导 + 明显长条：高度疑似胳膊
    if skin_tone and elongated and area >= int(fa * 0.0035):
        return True

    # 手–小臂走廊内 + 肉色 + 模板分不高
    if hand_bbox is not None:
        corridor = _hand_arm_corridor_bbox(hand_bbox, frame_shape)
        in_corridor = _point_inside_rect(int(cx), int(cy), corridor)
        if in_corridor and skin_tone and c < 0.58:
            return True
        if in_corridor and elongated and warm_no_blue and c < 0.40:
            return True

    # 画面下半 + 很扁的横条 + 暖色 + 低分：伸向前景的胳膊/袖子
    if cy > fh * 0.42 and long_horizontal and w >= int(fw * 0.28):
        if warm_no_blue and c < 0.42 and area >= int(fa * 0.005):
            return True

    return False


def _filter_labubu_arm_skin_false_positives(
    dets: list[Detection],
    frame_shape: Optional[tuple[int, int, int]],
    hand_bbox: Optional[tuple[int, int, int, int]],
) -> list[Detection]:
    if frame_shape is None or not dets:
        return dets
    return [
        d
        for d in dets
        if not (
            _is_labubu_detection(d)
            and _labubu_likely_arm_or_skin_false_positive(d, frame_shape, hand_bbox)
        )
    ]


def _filter_drink_boxes_overlapping_labubu(
    dets: list[Detection],
    frame_shape: Optional[tuple[int, int, int]] = None,
) -> list[Detection]:
    """
    只去掉「明显画在玩偶身上」的假饮料框；桌边可乐与拉布布略靠近不能删，否则只剩 labubu。
    小块模板误检的拉布布框不得用来删掉旁边的真芬达/可乐。
    拉布布 ORB 框过大时不得用来删罐——否则两罐只因「同框」被误杀。
    """
    lab_idxs = [
        i
        for i, d in enumerate(dets)
        if "labubu" in d.label.lower()
        or "labubiu" in d.label.lower()
        or "labiubiu" in d.label.lower()
    ]
    if not lab_idxs:
        return dets
    out: list[Detection] = []
    for d in dets:
        low = d.label.lower()
        if low not in _GENERIC_LABELS and low not in {"coke", "fanta", "sprite"}:
            out.append(d)
            continue
        drop = False
        da = _bbox_area(d.bbox)
        for i in lab_idxs:
            lb = dets[i].bbox
            la = _bbox_area(lb)
            if la < max(int(da * 0.40), 720):
                continue
            if frame_shape is not None and _labubu_bbox_too_large_to_suppress_drinks(
                lb, frame_shape, reference_drink_area=da,
            ):
                continue
            iou_v = _iou(d.bbox, lb)
            _inter, inter_over_min = _bbox_intersection_stats(d.bbox, lb)
            if iou_v >= 0.22 or (inter_over_min >= 0.38 and _inter >= 600):
                drop = True
                break
        if not drop:
            out.append(d)
    return out


def _stable_label_priority(lb: str) -> int:
    x = lb.lower()
    if "labubu" in x:
        return 100
    if x in {"fanta", "coke", "sprite"}:
        return 80
    if x in {"bottle", "can", "cup"}:
        return 10
    return 25


def _canonical_product_label(det: Detection) -> str:
    """
    把 YOLO 的 bottle / 模板误标的 coke 等统一成 fanta|coke|sprite|bottle，
    避免「同一罐这一帧叫芬达、下一帧叫瓶子」。
    """
    low = det.label.lower()
    col = (det.color or "").lower()
    x1, y1, x2, y2 = det.bbox
    w, hgt = max(1, x2 - x1), max(1, y2 - y1)
    tall_slim = hgt >= w * 0.92

    if "labubu" in low or "labubiu" in low or "labiubiu" in low:
        return "labubu"
    if low == "fanta":
        return "fanta"
    if low == "sprite":
        return "sprite"
    if low == "coke":
        if "orange" in col and "red" not in col:
            return "fanta"
        if "+" in col and "orange" in col and "red" in col:
            return "bottle"
        return "coke"

    if low not in {"bottle", "can", "cup"}:
        return low

    if "orange" in col and "blue" in col and not tall_slim:
        return "bottle"
    if "+" in col and "orange" in col and "red" in col:
        return "bottle"
    if "orange" in col and "red" not in col:
        return "fanta"
    # 与 _friendly_label 一致：橙色罐在 HSV 里常落在 yellow
    if "yellow" in col and "green" not in col and "red" not in col:
        return "fanta"
    if "red" in col and "orange" not in col:
        return "coke"
    if "green" in col:
        return "sprite"
    return low


def _merge_overlapping_detections(dets: list[Detection], iou_thresh: float = 0.38) -> list[Detection]:
    """同一物理物体多框（模板+YOLO 或重复）合并为一条，标签取优先级高的。"""
    n = len(dets)
    if n <= 1:
        return dets
    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        for j in range(i + 1, n):
            if _iou(dets[i].bbox, dets[j].bbox) >= iou_thresh:
                union(i, j)
    groups: dict[int, list[int]] = {}
    for i in range(n):
        r = find(i)
        groups.setdefault(r, []).append(i)
    out: list[Detection] = []
    for idxs in groups.values():
        cluster = [dets[i] for i in idxs]
        drink_m = [d for d in cluster if _is_drink_detection(d)]
        labu_m = [d for d in cluster if _is_labubu_detection(d)]
        # 模板在罐子上误成拉布布时，与 YOLO 饮料同簇必须保留饮料标签
        if drink_m and labu_m:
            best = max(
                drink_m,
                key=lambda d: (_stable_label_priority(d.label), d.confidence),
            )
        else:
            best = max(
                cluster,
                key=lambda d: (_stable_label_priority(d.label), d.confidence),
            )
        conf = max(d.confidence for d in cluster)
        out.append(
            Detection(
                label=best.label,
                confidence=conf,
                bbox=best.bbox,
                color=best.color,
            )
        )
    return out


def _stabilize_assistant_detections(
    detections: list[Detection],
    frame_shape: Optional[tuple[int, int, int]] = None,
) -> list[Detection]:
    if not detections:
        return []
    normalized: list[Detection] = []
    for d in detections:
        normalized.append(
            Detection(
                label=_canonical_product_label(d),
                confidence=d.confidence,
                bbox=d.bbox,
                color=d.color,
            )
        )
    merged = _merge_overlapping_detections(normalized, iou_thresh=0.36)
    if frame_shape is not None:
        merged = _filter_spurious_labubu_on_drinks(merged, frame_shape)
        drinks_present = any(_is_drink_detection(d) for d in merged)
        merged = _dedupe_labubu_spatial(
            merged, frame_shape, drinks_present=drinks_present,
        )
        # ORB 仍爆多误检时：有饮料则只保留面积最大的一只「拉布布」（通常是真玩偶）
        lab_ct = sum(1 for d in merged if _is_labubu_detection(d))
        dr_ct = sum(1 for d in merged if _is_drink_detection(d))
        if lab_ct > 2 and dr_ct >= 1:
            labus = [d for d in merged if _is_labubu_detection(d)]
            rest = [d for d in merged if not _is_labubu_detection(d)]
            labus.sort(key=lambda d: -_bbox_area(d.bbox))
            drink_n = sum(1 for d in merged if _is_drink_detection(d))
            keep_n = 1 if (drink_n >= 2 or lab_ct >= 5) else min(2, len(labus))
            merged = rest + labus[:keep_n]
        elif lab_ct > 5 and dr_ct == 0:
            # YOLO 没出饮料时仍可能满屏模板误检，只保留最大框当作玩偶
            labus = [d for d in merged if _is_labubu_detection(d)]
            rest = [d for d in merged if not _is_labubu_detection(d)]
            labus.sort(key=lambda d: -_bbox_area(d.bbox))
            merged = rest + labus[:1]
    return merged


# --------------- Exploration memory for smart guidance ---------------
# Stores {object_label: {"dist": float, "lr": str, "clock": str, "ts": float}}
_exploration_memory: dict[str, dict[str, Any]] = {}
_EXPLORE_MEMORY_TTL = 60.0  # forget after 60s of not asking


def _dist_phrase_zh(m: float, *, for_location_question: bool = False) -> str:
    if m <= 0.0:
        # 问方位时 m=0 常是「大框与手在画面上重叠」或参考点在手边，不等于真碰到
        if for_location_question:
            return "非常近，在伸手可及的范围内"
        return "你已经摸到了"
    if m <= 0.1:
        return "就在手边"
    if m <= 0.25:
        return "非常近，大约一掌距离"
    return f"离你大约{m:.1f}米"


def _dist_phrase_en(m: float, *, for_location_question: bool = False) -> str:
    if m <= 0.0:
        if for_location_question:
            return "very close, within reach"
        return "you are touching it"
    if m <= 0.1:
        return "right at your hand"
    if m <= 0.25:
        return "very close, within a palm's reach"
    return f"about {m:.1f} meters away"


def _exploration_hint(
    label: str,
    cur_dist: float,
    cur_lr: str,
    cur_clock: str,
    is_zh: bool,
    *,
    location_query: bool = False,
) -> str:
    """Compare with previous query for the same object and return a hint."""
    now = time.time()
    prev = _exploration_memory.get(label)
    # Update memory
    _exploration_memory[label] = {
        "dist": cur_dist, "lr": cur_lr, "clock": cur_clock, "ts": now,
    }
    if prev is None or (now - prev["ts"]) > _EXPLORE_MEMORY_TTL:
        return ""  # first query or too stale

    prev_dist = prev["dist"]
    delta = prev_dist - cur_dist  # positive = getting closer

    if cur_dist <= 0.0:
        if location_query:
            return ""
        return "太棒了，你摸到了！" if is_zh else "Great, you've reached it!"
    if delta > 0.15:
        if is_zh:
            return "方向很对，你离得越来越近了，继续！"
        return "Good direction, you're getting much closer, keep going!"
    if delta > 0.05:
        if is_zh:
            return "对的，在靠近了。"
        return "Yes, you're getting closer."
    if delta > -0.05:
        if cur_lr != prev["lr"]:
            if is_zh:
                return f"位置有点偏了，往{cur_lr}调整一下。"
            return f"Slightly off, adjust toward the {cur_lr}."
        if is_zh:
            return "距离差不多，稍微调整方向试试。"
        return "Distance is about the same, try adjusting your direction a little."
    # delta <= -0.05, getting farther
    if is_zh:
        return f"你走远了，往{cur_lr}方向回来一点。"
    return f"You're moving away, come back toward the {cur_lr}."


def _is_touch_confirm_question(utterance: str, raw: str, t: str) -> bool:
    """我摸到拉布布了吗 / 摸到的是可乐吗 / did I touch the coke / 有没有摸到 等"""
    if "am i touching" in raw or "did i touch" in raw or "have i touched" in raw:
        return True
    # 先排除「摸到芬达在哪吗」这类其实是在问方位/距离的句子
    loc_markers = (
        "在哪",
        "哪边",
        "哪里",
        "多远",
        "距离",
        "多少米",
        "在什么位置",
        "在哪个位置",
        "哪个方向",
        "往哪",
        "哪一面",
        "什么方位",
        "方位",
        "点钟",
    )
    if any(m in utterance for m in loc_markers):
        return False
    if any(m in t for m in ("where", "howfar", "howmanymeters")):
        return False

    touch_kw = (
        "摸到",
        "摸到的",
        "碰到",
        "摸的是",
        "摸到的是",
        "摸着",
        "正在摸",
        "摸到个",
        "摸到这个",
        "摸到这",
    )
    touch_kw_hit = any(k in utterance for k in touch_kw)

    # ASR 常只剩「可乐吗」「芬达吗」，没有「摸到」，会误走成「可乐在几点钟」
    compact = re.sub(r"[\s，。、；;]", "", utterance)
    obj_only = _canonical_object_from_text(utterance)
    if (
        not touch_kw_hit
        and obj_only
        and ("吗" in utterance or "么" in utterance or "没" in utterance)
        and len(compact) <= 14
    ):
        if "有没有" in utterance:
            return False
        if utterance.strip().startswith("有") and "摸" not in utterance:
            return False
        return True

    if not touch_kw_hit:
        return False
    if (
        "吗" in utterance
        or "么" in utterance
        or "没有" in utterance
        or "是不是" in utterance
        or "了吗" in utterance
        or "了没" in t
        or "对吧" in utterance
        or "对不对" in utterance
        or "对吗" in utterance
    ):
        return True
    # ASR 常吃掉句末「吗」：摸到/碰到 + 已识别物体名 → 仍按触摸确认处理
    obj = _canonical_object_from_text(utterance)
    if not obj:
        return False
    return True


def _reply_scene_query(
    utterance: str,
    detections: list[Detection],
    hand_point: Optional[tuple[int, int]],
    hand_bbox: Optional[tuple[int, int, int, int]],
    frame_shape: tuple[int, int, int],
    language: str,
    *,
    perspective_self: bool = True,
    drink_hints: bool = False,
    demo_detection_fallback: bool = False,
) -> Optional[str]:
    detections = _filter_false_positive_phones(detections, frame_shape)
    detections = _filter_spurious_labubu_on_drinks(detections, frame_shape)
    detections = _filter_drink_boxes_overlapping_labubu(detections, frame_shape)
    detections = _filter_labubu_spurious_on_hand(detections, hand_bbox, frame_shape)
    detections = _filter_labubu_arm_skin_false_positives(detections, frame_shape, hand_bbox)
    raw = utterance.lower()
    t = raw.replace(" ", "")
    is_zh = language.startswith("zh")
    requested = _canonical_object_from_text(utterance)
    req_color = _color_from_text(utterance)
    has_where = any(
        k in t
        for k in [
            "在哪",
            "哪边",
            "哪里",
            "方位",
            "方向",
            "几点",
            "在什么位置",
            "在哪个位置",
            "where",
            "direction",
            "position",
            "whichside",
            "which side",
        ]
    )
    has_distance = any(
        k in t
        for k in [
            "多远",
            "还有多远",
            "还有多少",
            "多少米",
            "距离",
            "多近",
            "distance",
            "howfar",
            "how far",
            "howmanymeters",
            "how many meters",
        ]
    )
    ask_all = any(
        k in t
        for k in [
            "有什么",
            "有哪些",
            "有啥",
            "有啥子",
            "看到了什么",
            "前面有啥",
            "前面有什么",
            "whatisinfront",
            "what do you see",
            "what's there",
        ]
    )
    ask_all = ask_all or any(
        phrase in raw
        for phrase in [
            "what is in front",
            "what do you see",
            "what's there",
            "what is there",
        ]
    )
    # ASR 变体：第二次说法略不同时仍能命中「列举前方物体」
    ask_all = ask_all or (
        "前面" in utterance
        and any(x in utterance for x in ("什么", "啥", "哪些", "啥子"))
    )
    ask_all = ask_all or (
        any(x in utterance for x in ("看到", "看见", "瞅见"))
        and any(x in utterance for x in ("什么", "啥", "哪些"))
    )

    if _is_touch_confirm_question(utterance, raw, t):
        href = _hand_reference_point(hand_point, hand_bbox)
        if href is None:
            if is_zh:
                return (
                    "暂时看不到你的手。请把手伸进画面里，或握住物体时露出手背，"
                    "我再帮你判断有没有摸到。"
                )
            return (
                "I can't see your hand. Please keep your hand in view, or show the back of your hand "
                "while holding the object, then ask again."
            )
        if requested:
            tl = [d for d in detections if _matches_requested_object(d, requested, req_color)]
            if not tl:
                name = requested
                disp_zh = {
                    "fanta": "芬达",
                    "coke": "可乐",
                    "sprite": "雪碧",
                    "labubu": "拉布布",
                }.get(requested, name)
                if is_zh:
                    return (
                        f"没有检测到{disp_zh}，没法判断有没有摸到。"
                        f"你可以先问「{disp_zh}在哪」。"
                    )
                return f"I don't see {name}, so I can't tell if you're touching it. Try asking where it is."
            touched_ok = [
                d
                for d in tl
                if _hand_touching_object(d, hand_point, hand_bbox, frame_shape)
                or _hand_grasp_touch_heuristic(d, hand_bbox, frame_shape)
                or _index_tip_near_object_touch_qa(d, hand_point, frame_shape)
            ]
            if touched_ok:
                names = [
                    _reply_spoken_label(
                        d, requested, language, req_color, drink_hints=drink_hints,
                    )
                    for d in touched_ok
                ]
                names = list(dict.fromkeys(names))
                if is_zh:
                    if len(names) == 1:
                        return f"是的，你摸到的就是{names[0]}。"
                    return "是的，你摸到了：" + "、".join(names) + "。"
                if len(names) == 1:
                    return f"Yes. You're touching {names[0]}."
                return "Yes. You're touching: " + ", ".join(names) + "."
            best = _pick_best_detection(
                tl,
                requested,
                requested_color=req_color,
                nav_point=href,
                frame_shape=frame_shape,
            )
            sl = _reply_spoken_label(
                best, requested, language, req_color, drink_hints=drink_hints,
            )
            amb_lab = ""
            if is_zh and requested == "labubu" and not req_color and len(tl) > 1:
                amb_lab = "桌上有不止一只拉布布，你也可以说「粉色拉布布在哪」先锁定颜色。"
            if is_zh:
                return (
                    f"还没有。目前没检测到手和{sl}叠在一起，可能是握拳握罐时手部关键点被挡住了。"
                    f"不必整条胳膊举高，试着把罐子放低一点、手指略松开，让镜头能看到一点手背或指节；"
                    f"或再问「{sl}在哪」。{amb_lab}"
                )
            amb_en = (
                " There are multiple Labubu-like dolls; say the color to disambiguate."
                if (requested == "labubu" and not req_color and len(tl) > 1)
                else ""
            )
            return (
                f"Not yet. I don't see your hand overlapping {sl}. "
                "Try loosening your grip so the camera can see your hand, or ask where it is."
                f"{amb_en}"
            )
        touched = [
            d
            for d in detections
            if _hand_touching_object(d, hand_point, hand_bbox, frame_shape)
            or _hand_grasp_touch_heuristic(d, hand_bbox, frame_shape)
            or _index_tip_near_object_touch_qa(d, hand_point, frame_shape)
        ]
        if touched:
            names = [
                _friendly_label(x.label, language, x.color, drink_hints=drink_hints) for x in touched
            ]
            names = list(dict.fromkeys(names))
            if is_zh:
                return "是的，你摸到了：" + "、".join(names) + "。"
            return "Yes. You're touching: " + ", ".join(names) + "."
        if is_zh:
            return (
                "没有。目前没检测到手和任何物体叠在一起。"
                "你可以把手摊开伸进画面，或问「某某在哪」。"
            )
        return (
            "No. I don't see your hand overlapping any object. "
            "Try an open hand in view, or ask where something is."
        )

    if ask_all:
        if not detections:
            return "前方暂时没有识别到目标物体。" if is_zh else "No objects detected in front."
        seen_id: set[str] = set()
        picked: list[Detection] = []
        for d in sorted(detections, key=lambda x: x.confidence, reverse=True):
            ik = (
                _ask_all_dedupe_key(d, frame_shape)
                if frame_shape is not None
                else _recent_seen_key(d)
            )
            if ik in seen_id:
                continue
            seen_id.add(ik)
            picked.append(d)
            if len(picked) >= 8:
                break
        labels = [
            _friendly_label(d.label, language, d.color, drink_hints=drink_hints) for d in picked
        ]
        labels = list(dict.fromkeys(labels))
        prefix = ""
        if demo_detection_fallback:
            prefix = (
                "这一帧画面有点跳，我按刚才扫到的说："
                if is_zh
                else "Frame is unstable; from a moment ago: "
            )
        if is_zh:
            return prefix + "我看到：" + "，".join(labels) + "。"
        return prefix + "I can see: " + ", ".join(labels) + "."

    target_list = [
        d for d in detections if _matches_requested_object(d, requested, req_color)
    ]
    if not target_list and requested:
        color_hint = _COLOR_ZH.get(req_color, req_color) if is_zh else req_color
        name_hint = requested if not req_color else f"{color_hint}{requested}"
        if is_zh:
            return f"暂时没有检测到{name_hint}。"
        return f"I cannot find {name_hint} right now."
    if not target_list:
        # 解析不出物体名却问了「在哪/多远」时，不能默认拿全场最高分的瓶子来答
        if not requested and (has_where or has_distance):
            if is_zh:
                return (
                    "没听清你想找哪一样东西。可以试着说：拉布布在哪、可乐或芬达在哪，"
                    "或者说前面有什么。"
                )
            return (
                "I didn't catch which object. Try: where is Labubu, where is the Coke or Fanta, "
                "or what is in front."
            )
        target_list = detections
    if not target_list:
        return "当前没有可用检测结果。你可以问：前面有什么，或某个物体在哪。" if is_zh else (
            "No detections available now. You can ask: what is in front, or where is an object."
        )

    loc_question = has_where or has_distance
    href = _hand_reference_point(hand_point, hand_bbox)
    best = _pick_best_detection(
        target_list,
        requested if requested else "",
        requested_color=req_color,
        nav_point=href,
        frame_shape=frame_shape,
        labubu_where_query=(requested == "labubu" and loc_question),
    )
    spoken_label = _reply_spoken_label(
        best, requested, language, req_color, drink_hints=drink_hints,
    )
    if href is not None:
        lr = _left_right_hand_to_object(
            href, best.center, frame_shape, language, perspective_self,
        )
        clock = _clock_hand_to_object(
            href, best.center, frame_shape, language, perspective_self,
        )
    else:
        lr = _left_right(best.center, frame_shape, language, perspective_self)
        clock = _clock_direction(best.center, frame_shape, language, perspective_self)
    cam_m = _estimate_distance_m(best, frame_shape, hand_point, hand_bbox)

    # 明确问「在哪/多远」时优先回答方位距离，避免和手摸到的别的物体串台
    if cam_m <= 0.0 and not loc_question:
        hint = _exploration_hint(spoken_label, cam_m, lr, clock, is_zh, location_query=False)
        if is_zh:
            return f"你摸到的是{spoken_label}！{hint}"
        return f"You are touching {spoken_label}! {hint}"

    hint = _exploration_hint(
        spoken_label, cam_m, lr, clock, is_zh, location_query=loc_question,
    )

    amb_multi_lab = ""
    if requested == "labubu" and not req_color and len(target_list) > 1:
        amb_multi_lab = (
            "（桌上好像不只一只拉布布，可以说「粉色拉布布在哪」锁定要摸的那一只。）"
            if is_zh
            else " (Multiple Labubu-like dolls visible; say the color to pick one.)"
        )

    # 有物体名但不是在问「在哪/多远」时，不要念成方位句（例如误过触摸分支时兜底）
    explicit_loc = has_where or has_distance
    if explicit_loc or (requested and not _is_touch_confirm_question(utterance, raw, t)):
        base = (
            f"{spoken_label}在{lr}，约{clock}，{_dist_phrase_zh(cam_m, for_location_question=loc_question)}。"
            if is_zh
            else f"{spoken_label} is at {clock} ({lr}), {_dist_phrase_en(cam_m, for_location_question=loc_question)}."
        )
        out = f"{base}{hint}" if hint else base
        return out + amb_multi_lab if amb_multi_lab else out

    base = (
        f"我理解为你在问位置。{spoken_label}在{lr}，约{clock}，{_dist_phrase_zh(cam_m, for_location_question=True)}。"
        if is_zh
        else f"I assume you are asking location. {spoken_label} is at {clock} ({lr}), {_dist_phrase_en(cam_m, for_location_question=True)}."
    )
    suffix = (
        "你也可以问：前面有什么，或某某离我多远。"
        if is_zh
        else " You can also ask: what is in front, or how far is a specific object."
    )
    out = f"{base}{hint}{suffix}" if hint else f"{base}{suffix}"
    return out + amb_multi_lab if amb_multi_lab else out


def _should_auto_speak_guidance(args: argparse.Namespace) -> bool:
    # In continuous QnA mode, automatic per-frame guidance speech is noisy and
    # can interrupt question-answer replies. Keep guidance text on screen, but
    # reserve speech channel for QnA/commands.
    if args.assistant_mode and args.voice_control:
        return False
    return True


def _resolve_reply_lang(user_lang: str, lang_hint: str = "") -> str:
    if user_lang in ("zh", "en"):
        return user_lang
    if lang_hint in ("zh", "en"):
        return lang_hint
    return "zh"


def _infer_lang_from_text(text: str) -> str:
    for ch in text:
        if "a" <= ch.lower() <= "z":
            return "en"
    return "zh"


def _is_assistant_greeting(text: str) -> bool:
    compact = text.lower().replace(" ", "")
    if any(tok in compact for tok in ["你好", "您好"]):
        return True
    raw = text.lower()
    if re.search(r"\bhello\b", raw) or re.search(r"\bhi\b", raw):
        return True
    if any(tok in compact for tok in ["小助理", "小助手", "小住理", "小助力"]):
        return True
    # Keep same fuzzy wake tolerance as simple voice loop.
    if "小" in compact and any(m in compact for m in ["助", "手", "住", "主", "术"]) and any(
        e in compact for e in ["理", "里", "力", "立"]
    ):
        return True
    return False


def _is_assistant_greeting_for_session(text: str, session_lang: str) -> bool:
    compact = text.lower().replace(" ", "")
    raw = text.lower()
    if session_lang == "en":
        return bool(re.search(r"\bhello\b", raw) or re.search(r"\bhi\b", raw))
    if session_lang == "zh":
        if any(tok in compact for tok in ["你好", "您好"]):
            return True
        if any(tok in compact for tok in ["小助理", "小助手", "小住理", "小助力"]):
            return True
        return "小" in compact and any(m in compact for m in ["助", "手", "住", "主", "术"]) and any(
            e in compact for e in ["理", "里", "力", "立"]
        )
    return _is_assistant_greeting(text)


def _parse_language_choice(text: str) -> str:
    compact = text.lower().replace(" ", "")
    zh_aliases = [
        "汉语",
        "普通话",
        "国语",
        "普通",
        "普话",
        "普通化",
        "普同话",
        "普通花",
        "请说普通话",
        "请你说普通话",
        "我说普通话",
        "我要说普通话",
        "zhongwen",
        "chinese",
        "speakchinese",
        "pleasespeakchinese",
        "switchtochinese",
        "switchchinese",
        "usechinese",
        "chines",
        "chine",
        "mandarin",
        "mandrin",
        "cn",
    ]
    en_aliases = [
        "英文",
        "英语",
        "请说英文",
        "请你说英文",
        "我说英文",
        "我要说英文",
        "说英文",
        "用英文",
        "english",
        "yingwen",
        "en",
        "英",
    ]
    if any(tok in compact for tok in zh_aliases):
        return "zh"
    if any(tok in compact for tok in en_aliases):
        return "en"
    return ""


def _is_explicit_language_switch(text: str, target: str) -> bool:
    compact = text.lower().replace(" ", "")
    if target == "zh":
        strict = [
            "请说普通话",
            "请你说普通话",
            "我说普通话",
            "我要说普通话",
            "说普通话",
            "用普通话",
            "请说汉语",
            "请你说汉语",
            "speakchinese",
            "pleasespeakchinese",
            "switchtochinese",
            "usechinese",
            "speakmandarin",
        ]
    else:
        strict = [
            "请说英文",
            "请你说英文",
            "我说英文",
            "我要说英文",
            "说英文",
            "用英文",
            "speakenglish",
            "pleasespeakenglish",
            "switchtoenglish",
            "useenglish",
        ]
    for k in strict:
        if compact == k:
            return True
        if compact.startswith(k) and len(compact) - len(k) <= 8:
            return True
        if compact.endswith(k) and len(compact) - len(k) <= 8:
            return True
    return False


def _normalize_utterance(text: str) -> str:
    return re.sub(r"[^\w\u4e00-\u9fff]+", "", text.lower())


def _speak_and_gate(
    text: str,
    speech: SpeechEngine,
    voice_listener: VoiceCommandListener,
    runtime_state: dict,
) -> None:
    voice_listener.set_input_enabled(False)
    speech.maybe_speak(text, force=True)
    voice_listener.drain_actions()
    runtime_state["speech_lock_until"] = time.time() + _speech_lock_seconds(text)


def _speech_lock_seconds(text: str) -> float:
    # Keep ASR gate aligned with simple voice loop behavior.
    n = len((text or "").strip())
    return min(3.6, max(1.2, 0.1 * n))


def _prune_recent_seen(
    recent_seen: dict[str, tuple[Detection, float]],
    now_ts: float,
    ttl_s: float,
) -> None:
    for k, (d, ts) in list(recent_seen.items()):
        eff = _effective_memory_ttl_for_detection(d, ttl_s)
        if now_ts - ts > eff:
            recent_seen.pop(k, None)


def _update_recent_seen(
    recent_seen: dict[str, tuple[Detection, float]],
    detections: list[Detection],
    now_ts: float,
    frame_shape: Optional[tuple[int, int, int]] = None,
) -> None:
    for d in detections:
        key = _memory_key_for_detection(d, frame_shape)
        prev = recent_seen.get(key)
        if prev is None or d.confidence >= prev[0].confidence:
            recent_seen[key] = (d, now_ts)


def _recent_to_list(
    recent_seen: dict[str, tuple[Detection, float]],
    now_ts: float,
    ttl_s: float,
) -> list[Detection]:
    out: list[Detection] = []
    for d, ts in recent_seen.values():
        eff = _effective_memory_ttl_for_detection(d, ttl_s)
        if now_ts - ts <= eff:
            out.append(d)
    return out


# 当前帧 + 短期记忆都空时，用「最近一次成功识别」兜底，避免演示时第二遍问「前面有什么」变没东西
_QA_SCENE_SNAPSHOT_TTL_S = 30.0


def _qa_sanitize_detections_for_list(
    dets: list[Detection],
    frame_shape: tuple[int, int, int],
) -> list[Detection]:
    """
    「前面有什么」列举用：按画面位置区分多罐饮料，避免两个 bottle 共用同一 key 只剩一罐；
    并对拉布布做空间 NMS，避免颜色串抖动念出一堆拉布布。
    """
    if not dets:
        return []
    fh, fw = frame_shape[0], frame_shape[1]
    diag = max(1.0, math.hypot(fw, fh))
    gw = max(48, min(fw, fh) // 7)

    drinks = [d for d in dets if _is_drink_detection(d)]
    labus = [d for d in dets if _is_labubu_detection(d)]
    others = [
        d for d in dets
        if not _is_drink_detection(d) and not _is_labubu_detection(d)
    ]

    seen_drink: set[str] = set()
    out_drinks: list[Detection] = []
    for d in sorted(drinks, key=lambda x: -x.confidence):
        inf = _infer_drink_from_det(d)
        low = d.label.lower()
        brand = inf if inf else low
        cx, cy = d.center
        k = f"{brand}|{int(cx // gw)}|{int(cy // gw)}"
        if k in seen_drink:
            continue
        seen_drink.add(k)
        out_drinks.append(d)

    labus.sort(key=lambda x: -x.confidence)
    min_d = diag * 0.168
    kept_lab: list[Detection] = []
    centers: list[tuple[int, int]] = []
    # 桌上已稳定看到两罐及以上饮料时，口播里最多保留 1 只拉布布（典型课堂演示布局）
    max_lab = 1 if len(out_drinks) >= 2 else 2
    for d in labus:
        cx, cy = d.center
        if any(math.hypot(cx - kx, cy - ky) < min_d for kx, ky in centers):
            continue
        if len(kept_lab) >= max_lab:
            break
        centers.append((cx, cy))
        kept_lab.append(d)

    seen_o: set[str] = set()
    out_others: list[Detection] = []
    for d in sorted(others, key=lambda x: -x.confidence):
        cx, cy = d.center
        k = f"{d.label.lower()}|{int(cx // gw)}|{int(cy // gw)}"
        if k in seen_o:
            continue
        seen_o.add(k)
        out_others.append(d)

    merged = out_drinks + kept_lab + out_others
    merged.sort(key=lambda x: -x.confidence)
    return merged[:12]


def _ask_all_dedupe_key(
    d: Detection,
    frame_shape: tuple[int, int, int],
) -> str:
    """与 _qa_sanitize 一致：多罐饮料按格子区分，避免两个 bottle 只报一次。"""
    fh, fw = frame_shape[0], frame_shape[1]
    gw = max(48, min(fw, fh) // 7)
    if _is_drink_detection(d):
        inf = _infer_drink_from_det(d)
        brand = inf if inf else d.label.lower()
        cx, cy = d.center
        return f"d|{brand}|{int(cx // gw)}|{int(cy // gw)}"
    return _recent_seen_key(d)


def _build_merged_for_qa(
    scene: list[Detection],
    recent_seen: dict[str, tuple[Detection, float]],
    now_ts: float,
    memory_ttl: float,
    snapshot_dets: Optional[list[Detection]],
    snapshot_ts: float,
    frame_shape: Optional[tuple[int, int, int]] = None,
) -> tuple[list[Detection], bool]:
    """
    Returns (merged, used_snapshot_only).
    used_snapshot_only True 表示本帧 live 为空，只靠演示快照在答。
    """
    live = list(scene) + _recent_to_list(recent_seen, now_ts, memory_ttl)
    if live:
        if frame_shape is not None:
            live = _qa_sanitize_detections_for_list(live, frame_shape)
        return live, False
    if (
        snapshot_dets
        and (now_ts - snapshot_ts) <= _QA_SCENE_SNAPSHOT_TTL_S
    ):
        snap = [
            Detection(d.label, d.confidence, d.bbox, d.color) for d in snapshot_dets
        ]
        if frame_shape is not None:
            snap = _qa_sanitize_detections_for_list(snap, frame_shape)
        return snap, True
    return [], False


def make_detector(args: argparse.Namespace, cfg: DemoConfig) -> Any:
    labels = [x.strip() for x in args.target_labels.split(",") if x.strip()]
    if args.detector == "color":
        return ColorObjectDetector(min_contour_area=cfg.min_contour_area, label=args.target_label)
    if args.detector == "template":
        return TemplateObjectDetector(reference_dir=args.reference_dir, label=args.target_label)
    return YOLOObjectDetector(
        target_label=args.target_label,
        target_labels=labels,
        conf_threshold=0.3,
    )


def init_csv_logger(log_file: str) -> tuple[Optional[Any], Optional[csv.writer]]:
    if not log_file or log_file.strip().lower() in {"none", "null", "off"}:
        return None, None

    path = Path(log_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    fp = path.open("w", newline="", encoding="utf-8")
    writer = csv.writer(fp)
    writer.writerow(
        [
            "frame_id",
            "timestamp",
            "object_detected",
            "hand_detected",
            "distance_px",
            "instruction",
            "fps",
        ]
    )
    return fp, writer


def _draw_dets_merge_current_and_memory(
    current: list[Detection],
    recent: list[Detection],
    frame_shape: Optional[tuple[int, int, int]] = None,
) -> list[Detection]:
    """
    YOLO 每帧都稳，ORB 模板常会断几帧。若当前帧只有饮料没有拉布布，
    不能把记忆里的拉布布丢掉，否则红框会「消失」。
    """
    out = list(current)
    have = {
        _memory_key_for_detection(d, frame_shape) if frame_shape is not None else _recent_seen_key(d)
        for d in out
    }
    for d in recent:
        key = (
            _memory_key_for_detection(d, frame_shape)
            if frame_shape is not None
            else _recent_seen_key(d)
        )
        if key in have:
            continue
        if any(_iou(d.bbox, o.bbox) > 0.55 for o in out):
            continue
        out.append(d)
        have.add(key)
    # 记忆 + 当前帧叠在一起容易残留多个近邻框，绘制前再并一次，避免满屏框
    out = _merge_overlapping_detections(out, iou_thresh=0.26)
    out.sort(key=lambda x: x.confidence, reverse=True)
    return out[:10]


def draw_object(frame, detection: Optional[Detection]) -> None:
    if detection is None:
        return
    x1, y1, x2, y2 = detection.bbox
    low = detection.label.lower()
    # 模板拉布布更容易闪断，用更粗、品红色框便于和 YOLO 饮料区分
    if "labubu" in low or "labubiu" in low or "labiubiu" in low:
        color = (255, 0, 255)
        thick = 3
    else:
        color = (0, 0, 255)
        thick = 2
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)
    cv2.circle(frame, detection.center, 5, color, -1)
    tag = detection.label
    if detection.color:
        tag = f"{detection.color} {tag}"
    cv2.putText(
        frame,
        f"{tag} {detection.confidence:.2f}",
        (x1, max(20, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (180, 100, 255) if color == (255, 0, 255) else (60, 60, 255),
        2,
        cv2.LINE_AA,
    )


def draw_hand(frame, hand_state: Optional[HandState]) -> None:
    if hand_state is None:
        return
    x1, y1, x2, y2 = hand_state.bbox
    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 0), 2)
    cv2.circle(frame, hand_state.index_tip, 6, (255, 255, 0), -1)
    cv2.putText(
        frame,
        f"hand {hand_state.confidence:.2f}",
        (x1, max(20, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 0),
        2,
        cv2.LINE_AA,
    )


def draw_status(
    frame,
    instruction: str,
    distance_px: Optional[float],
    fps: float,
    mode: str,
    flip: str = "none",
    rotate: str = "0",
) -> None:
    if distance_px is None:
        distance_text = "distance: N/A"
    else:
        distance_text = f"distance: {distance_px:.1f}px"

    cv2.putText(
        frame,
        f"mode: {mode} | flip:{flip} rotate:{rotate} | {distance_text} | fps: {fps:.1f}",
        (18, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (80, 220, 80),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        instruction,
        (18, 56),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        "Press Q to quit",
        (18, frame.shape[0] - 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (210, 210, 210),
        1,
        cv2.LINE_AA,
    )


def _handle_voice_action(
    action: VoiceAction,
    state: dict[str, Any],
    detector: Any,
    speech: SpeechEngine,
    language: str,
) -> bool:
    is_zh = language.startswith("zh")
    if action.action == "pause":
        state["paused"] = True
        state["status"] = "语音指令：已暂停引导。" if is_zh else "Voice command: guidance paused."
    elif action.action == "resume":
        state["paused"] = False
        state["status"] = "语音指令：继续引导。" if is_zh else "Voice command: guidance resumed."
    elif action.action == "quit":
        state["quit"] = True
        state["status"] = "语音指令：退出程序。" if is_zh else "Voice command: quit."
    elif action.action == "set_target":
        value = action.value
        state["target_label"] = value
        if hasattr(detector, "set_target_label"):
            detector.set_target_label(value)
        state["status"] = (
            f"语音指令：目标已切换为 {value}" if is_zh else f"Voice command: target set to {value}"
        )
    elif action.action == "set_lang":
        chosen = (action.value or "").strip().lower()
        if chosen in {"zh", "en"}:
            now_ts = time.time()
            # Ignore rapid duplicate language switches from ASR bursts.
            if (
                chosen == state.get("session_lang")
                and now_ts - float(state.get("last_lang_switch_ts", 0.0)) < 1.5
            ):
                return False
            state["session_lang"] = chosen
            state["startup_stage"] = "ready"
            state["last_lang_switch_ts"] = now_ts
            state["status"] = (
                "好的，普通话。请提问。"
                if chosen == "zh"
                else "Okay, English. Please ask."
            )
        else:
            return False
    else:
        return False
    if action.action == "set_lang":
        speech.maybe_speak(state["status"], force=True)
    else:
        speech.maybe_speak(state["status"])
    return True


def run_webcam(args: argparse.Namespace, cfg: DemoConfig) -> None:
    if args.strict_realtime:
        # Favor strict live state over temporal smoothing.
        args.memory_ttl = min(args.memory_ttl, 0.8)
        args.use_partial_asr = True
        args.classroom_mode = True
        # Slightly stricter confidence to avoid stale/noisy detections.
        args.assistant_yolo_conf = max(args.assistant_yolo_conf, 0.25)

    window_name = "Vision-Assisted Grasping Demo"
    ui_state: dict[str, Any] = {
        "flip": args.flip,
        "rotate": args.rotate,
        "ptt_mode": args.ptt_mode,
        "rects": {},
    }
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, _make_mouse_callback(ui_state))

    source = args.source_url.strip() if args.source_url else ""
    cap = cv2.VideoCapture(source if source else args.camera_id)
    if not cap.isOpened():
        if source:
            raise RuntimeError(f"Cannot open camera stream URL: {source}")
        raise RuntimeError(f"Cannot open camera index {args.camera_id}.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.frame_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.frame_height)

    detector = make_detector(args, cfg)
    assistant_yolo = None
    assistant_template = None
    if args.assistant_mode:
        yolo_labels = [x.strip().lower() for x in args.target_labels.split(",") if x.strip()]
        if not yolo_labels:
            # Exclude cell phone by default — laptop screen is often mis-detected as phone.
            yolo_labels = ["bottle", "can", "cup"]
        try:
            assistant_yolo = YOLOObjectDetector(
                target_label="any",
                target_labels=yolo_labels,
                conf_threshold=args.assistant_yolo_conf,
            )
        except Exception as exc:
            print(f"[Assistant] YOLO init failed: {exc}")
            assistant_yolo = None
        try:
            assistant_template = TemplateObjectDetector(
                reference_dir=args.reference_dir,
                label="labubu",
                min_inliers=args.template_min_inliers,
            )
        except Exception as exc:
            print(f"[Assistant] Template init skipped: {exc}")
            assistant_template = None

    try:
        hand_tracker = MediaPipeHandTracker()
    except RuntimeError as exc:
        print(f"[Warning] {exc}")
        hand_tracker = None

    guidance = GuidanceEngine(
        x_deadzone_px=cfg.x_deadzone_px,
        y_deadzone_px=cfg.y_deadzone_px,
        reach_distance_px=cfg.reach_distance_px,
        grasp_distance_px=cfg.grasp_distance_px,
        language=args.lang,
    )
    speech = SpeechEngine(
        enabled=not args.no_speech,
        cooldown_s=cfg.speech_cooldown_s,
        language=args.lang,
    )
    use_voice_engine = args.assistant_mode and args.voice_control
    voice_engine: VoiceInteractionEngine | None = None
    if use_voice_engine:
        if not args.wake_word.strip():
            args.wake_word = "小助理,hello"
        voice_engine = VoiceInteractionEngine(
            vosk_model_path=args.vosk_model,
            vosk_model_en_path=args.vosk_model_en,
            mic_device=-1 if args.mic_device < 0 else args.mic_device,
            wake_word=args.wake_word,
        )
        voice_listener = VoiceCommandListener(enabled=False)
    else:
        if args.assistant_mode and not args.wake_word.strip():
            args.wake_word = "小助理,hello"
        voice_listener = VoiceCommandListener(
            enabled=args.voice_control,
            model_path=args.vosk_model,
            model_path_en=args.vosk_model_en,
            mic_device=None if args.mic_device < 0 else args.mic_device,
            language=args.lang,
            wake_word=args.wake_word,
            question_only=True,
            use_partial_asr=args.use_partial_asr,
            classroom_mode=args.classroom_mode,
            wake_window_s=args.wake_window,
            fixed_phrase_mode=args.fixed_phrase_mode,
        )
    log_fp, log_writer = init_csv_logger(args.log_file)

    frame_id = 0
    runtime_state: dict[str, Any] = {
        "paused": False,
        "quit": False,
        "status": "",
        # In assistant mode, do not force a fixed target by default.
        # This keeps behavior natural: user asks for an object, system answers directly.
        "target_label": "any" if args.assistant_mode else args.target_label,
        "recent_seen": {},
        "startup_stage": "await_greeting" if args.assistant_mode and args.voice_control else "ready",
        "session_lang": "",
        "last_utt_key": "",
        "last_utt_ts": 0.0,
        "speech_lock_until": 0.0,
        "wake_count": 0,
        "last_lang_switch_ts": 0.0,
        "hand_sticky_bbox": None,
        "hand_sticky_tip": None,
        "hand_sticky_until": 0.0,
        # 演示兜底：最近一次非空稳定检测（与 memory_ttl 独立，见 _build_merged_for_qa）
        "scene_snapshot_dets": None,
        "scene_snapshot_ts": 0.0,
    }
    # 握拳抓罐时手部关键点易丢，略延长「上一帧手框」供触碰判断与问答
    _HAND_STICKY_S = 1.85
    pending_utterances: list[str] = []
    ptt_hold_until = 0.0
    ptt_toggle_on = True
    ptt_enabled = True

    try:
        while True:
            t0 = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                print("[Warning] Camera frame read failed. Exiting.")
                break
            frame = transform_frame(frame, ui_state["flip"], ui_state["rotate"])
            now_ts = time.time()

            if use_voice_engine:
                cmd = voice_engine.pop_command() if voice_engine else None
                while cmd:
                    c, _ = cmd
                    if c == "pause":
                        runtime_state["paused"] = True
                    elif c == "resume":
                        runtime_state["paused"] = False
                    elif c == "quit":
                        runtime_state["quit"] = True
                    cmd = voice_engine.pop_command() if voice_engine else None
                if voice_engine and voice_engine.quit_requested:
                    runtime_state["quit"] = True
                if voice_engine and voice_engine.last_spoken:
                    runtime_state["status"] = f"问答：{voice_engine.last_spoken}"
                if voice_engine:
                    runtime_state["session_lang"] = voice_engine.session_lang
            else:
                mode = ui_state["ptt_mode"]
                if mode == "off":
                    ptt_enabled = True
                elif mode == "hold":
                    ptt_enabled = now_ts <= ptt_hold_until
                else:
                    ptt_enabled = ptt_toggle_on
                lock_until = float(runtime_state.get("speech_lock_until", 0.0))
                voice_listener.set_input_enabled(ptt_enabled and now_ts >= lock_until)
                voice_listener.set_session_info(
                    runtime_state.get("session_lang", ""),
                    runtime_state.get("startup_stage", "") == "ready",
                )

                while True:
                    action = voice_listener.pop_action()
                    if action is None:
                        break
                    if action.action == "utterance":
                        now_local = time.time()
                        lang_choice = _parse_language_choice(action.raw_text)
                        current_lang = runtime_state.get("session_lang", "")
                        is_greeting = _is_assistant_greeting_for_session(action.raw_text, current_lang)
                        utt_key = _normalize_utterance(action.raw_text)
                        if (
                            utt_key
                            and utt_key == runtime_state.get("last_utt_key", "")
                            and now_local - float(runtime_state.get("last_utt_ts", 0.0)) < 0.6
                        ):
                            continue
                        runtime_state["last_utt_key"] = utt_key
                        runtime_state["last_utt_ts"] = now_local
                        stage = runtime_state.get("startup_stage", "ready")
                        if args.voice_control and stage == "await_greeting":
                            if not lang_choice and not is_greeting:
                                continue
                            runtime_state["wake_count"] = int(runtime_state.get("wake_count", 0)) + 1
                            if lang_choice:
                                runtime_state["session_lang"] = lang_choice
                                runtime_state["startup_stage"] = "ready"
                                runtime_state["last_lang_switch_ts"] = now_local
                                prompt = "好的，普通话。请提问。" if lang_choice == "zh" else "Okay, English. Please ask."
                            else:
                                runtime_state["startup_stage"] = "await_language"
                                prompt = "我在。请你说：请说普通话，或者请说英文。"
                            runtime_state["status"] = f"问答：{prompt}"
                            _speak_and_gate(prompt, speech, voice_listener, runtime_state)
                            pending_utterances.clear()
                            print(f"[VoiceQ] {action.raw_text}")
                            continue
                        if args.voice_control and is_greeting:
                            runtime_state["wake_count"] = int(runtime_state.get("wake_count", 0)) + 1
                            if runtime_state.get("session_lang") in {"zh", "en"}:
                                chosen = runtime_state["session_lang"]
                                prompt = "我在，请提问。" if chosen == "zh" else "I'm here. Please ask."
                                runtime_state["startup_stage"] = "ready"
                            else:
                                prompt = "我在。请你说：请说普通话，或者请说英文。"
                                runtime_state["startup_stage"] = "await_language"
                            runtime_state["status"] = f"问答：{prompt}"
                            _speak_and_gate(prompt, speech, voice_listener, runtime_state)
                            pending_utterances.clear()
                            print(f"[VoiceQ] {action.raw_text}")
                            continue
                        if args.voice_control and lang_choice:
                            prev_lang = runtime_state.get("session_lang", "")
                            if (
                                stage == "ready"
                                and prev_lang in {"zh", "en"}
                                and lang_choice != prev_lang
                            ):
                                if not _is_explicit_language_switch(action.raw_text, lang_choice):
                                    continue
                                if now_local - float(runtime_state.get("last_lang_switch_ts", 0.0)) < 1.2:
                                    continue
                            runtime_state["session_lang"] = lang_choice
                            runtime_state["startup_stage"] = "ready"
                            runtime_state["last_lang_switch_ts"] = now_local
                            prompt = "好的，普通话。请提问。" if lang_choice == "zh" else "Okay, English. Please ask."
                            runtime_state["status"] = f"问答：{prompt}"
                            _speak_and_gate(prompt, speech, voice_listener, runtime_state)
                            pending_utterances.clear()
                            print(f"[VoiceQ] {action.raw_text}")
                            continue
                        if args.voice_control and stage == "await_language":
                            continue
                        print(f"[VoiceQ] {action.raw_text}")
                        pending_utterances.append(action.raw_text)
                        if len(pending_utterances) > 4:
                            pending_utterances[:] = pending_utterances[-4:]
                        continue
                    reply_lang = _resolve_reply_lang(args.lang, action.lang_hint)
                    if action.action == "set_lang":
                        voice_listener.set_input_enabled(False)
                    handled = _handle_voice_action(action, runtime_state, detector, speech, reply_lang)
                    if handled and action.action == "set_lang":
                        voice_listener.drain_actions()
                        runtime_state["speech_lock_until"] = time.time() + _speech_lock_seconds(
                            str(runtime_state.get("status", ""))
                        )
                        pending_utterances.clear()
                    if handled:
                        print(f"[Voice] {action.raw_text} -> {action.action} {action.value}")

            object_point = None
            hand_point = None
            hand_bbox: Optional[tuple[int, int, int, int]] = None
            hand_point_qa: Optional[tuple[int, int]] = None
            hand_bbox_qa: Optional[tuple[int, int, int, int]] = None
            scene_detections: list[Detection] = []
            if runtime_state["paused"]:
                detection = None
                hand_state = None
                guidance_output = guidance.generate(None, None)
                guidance_output.text = (
                    "已暂停。请说继续或恢复。" if args.lang == "zh" else "Paused. Say resume or continue."
                )
            else:
                hand_state = hand_tracker.detect(frame) if hand_tracker is not None else None
                hand_point = hand_state.index_tip if hand_state is not None else None
                hand_bbox = hand_state.bbox if hand_state is not None else None
                if hand_state is not None:
                    runtime_state["hand_sticky_bbox"] = hand_state.bbox
                    runtime_state["hand_sticky_tip"] = hand_state.index_tip
                    runtime_state["hand_sticky_until"] = now_ts + _HAND_STICKY_S
                hand_point_qa = hand_point
                hand_bbox_qa = hand_bbox
                if hand_state is None and now_ts <= float(
                    runtime_state.get("hand_sticky_until", 0.0)
                ):
                    hand_bbox_qa = runtime_state.get("hand_sticky_bbox")
                    hand_point_qa = runtime_state.get("hand_sticky_tip")

                if args.assistant_mode:
                    yolo_dets: list[Detection] = []
                    tpl_dets: list[Detection] = []
                    if assistant_yolo is not None:
                        yolo_dets = assistant_yolo.detect_all(frame)
                    if assistant_template is not None:
                        tpl_dets = assistant_template.detect_all(frame)
                    scene_detections.extend(tpl_dets)
                    # 不再因「与模板框重叠」丢弃 YOLO：模板在易拉罐上误检拉布布时会把真饮料框整没。
                    for yd in yolo_dets:
                        scene_detections.append(yd)
                    for det in scene_detections:
                        if not det.color:
                            det.color = dominant_color(frame, det.bbox)
                    # 先去掉「罐子上误检的拉布布」，再压玩偶上的假 bottle；顺序反了会把真饮料全删掉
                    scene_detections[:] = _filter_spurious_labubu_on_drinks(
                        scene_detections, frame.shape,
                    )
                    scene_detections[:] = _filter_yolo_generic_on_labubu(
                        scene_detections, frame.shape,
                    )
                    scene_detections[:] = _filter_drink_boxes_overlapping_labubu(
                        scene_detections, frame.shape,
                    )
                    scene_detections[:] = _filter_false_positive_phones(scene_detections, frame.shape)
                    scene_detections[:] = _filter_labubu_spurious_on_hand(
                        scene_detections, hand_bbox_qa, frame.shape,
                    )
                    scene_detections[:] = _filter_labubu_arm_skin_false_positives(
                        scene_detections, frame.shape, hand_bbox_qa,
                    )
                    scene_detections[:] = _stabilize_assistant_detections(
                        scene_detections, frame.shape,
                    )
                    if not args.strict_realtime and args.memory_ttl >= 1.5:
                        scene_detections[:] = _holdover_labubu_from_memory(
                            scene_detections,
                            runtime_state["recent_seen"],
                            now_ts,
                            args.memory_ttl,
                            frame.shape,
                        )
                        scene_detections[:] = _filter_labubu_spurious_on_hand(
                            scene_detections, hand_bbox_qa, frame.shape,
                        )
                        scene_detections[:] = _filter_labubu_arm_skin_false_positives(
                            scene_detections, frame.shape, hand_bbox_qa,
                        )
                    if scene_detections:
                        runtime_state["scene_snapshot_dets"] = [
                            Detection(d.label, d.confidence, d.bbox, d.color)
                            for d in scene_detections
                        ]
                        runtime_state["scene_snapshot_ts"] = now_ts
                    _prune_recent_seen(runtime_state["recent_seen"], now_ts, args.memory_ttl)
                    _update_recent_seen(
                        runtime_state["recent_seen"], scene_detections, now_ts, frame.shape,
                    )

                    href_nav = _hand_reference_point(hand_point_qa, hand_bbox_qa)
                    tl_voice = str(runtime_state["target_label"]).strip()
                    tl_lower = tl_voice.lower()
                    canon_tgt = _canonical_object_from_text(tl_voice)
                    color_tgt = _color_from_text(tl_voice)
                    is_any_target = tl_lower in {"", "any", "*"}

                    if is_any_target:
                        target_hits = list(scene_detections)
                    elif canon_tgt:
                        target_hits = [
                            d
                            for d in scene_detections
                            if _matches_requested_object(d, canon_tgt, color_tgt)
                        ]
                    else:
                        # 口语目标没被解析成 coke/labubu 等时，禁止「空关键词=匹配全部」否则必偏到瓶子
                        target_hits = []

                    if target_hits:
                        detection = _pick_best_detection(
                            target_hits,
                            canon_tgt if canon_tgt else "",
                            requested_color=color_tgt,
                            nav_point=href_nav,
                            frame_shape=frame.shape,
                        )
                    elif is_any_target and scene_detections:
                        detection = _pick_best_detection(
                            scene_detections,
                            "",
                            requested_color="",
                            nav_point=href_nav,
                            frame_shape=frame.shape,
                        )
                    else:
                        # Fallback to short-term memory to reduce flicker.
                        recent_items = _recent_to_list(
                            runtime_state["recent_seen"], now_ts, args.memory_ttl,
                        )
                        if recent_items and canon_tgt:
                            rh = [
                                d
                                for d in recent_items
                                if _matches_requested_object(d, canon_tgt, color_tgt)
                            ]
                            if rh:
                                detection = _pick_best_detection(
                                    rh,
                                    canon_tgt,
                                    requested_color=color_tgt,
                                    nav_point=href_nav,
                                    frame_shape=frame.shape,
                                )
                            elif is_any_target:
                                detection = _pick_best_detection(
                                    recent_items,
                                    "",
                                    requested_color="",
                                    nav_point=href_nav,
                                    frame_shape=frame.shape,
                                )
                            else:
                                detection = None
                        elif recent_items and is_any_target:
                            detection = _pick_best_detection(
                                recent_items,
                                "",
                                requested_color="",
                                nav_point=href_nav,
                                frame_shape=frame.shape,
                            )
                        else:
                            detection = None
                else:
                    detection = detector.detect(frame)
                    if detection is not None:
                        scene_detections.append(detection)

                object_point = detection.center if detection is not None else None
                guidance_output = guidance.generate(hand_point, object_point)
                if _should_auto_speak_guidance(args):
                    speech.maybe_speak(guidance_output.text)

            if use_voice_engine and voice_engine and not runtime_state["paused"]:
                q = voice_engine.pop_question()
                if q:
                    q_text, q_lang = q
                    _prune_recent_seen(runtime_state["recent_seen"], now_ts, args.memory_ttl)
                    merged, used_snap = _build_merged_for_qa(
                        scene_detections,
                        runtime_state["recent_seen"],
                        now_ts,
                        args.memory_ttl,
                        runtime_state.get("scene_snapshot_dets"),
                        float(runtime_state.get("scene_snapshot_ts", 0.0)),
                        frame_shape=frame.shape,
                    )
                    reply = _reply_scene_query(
                        utterance=q_text,
                        detections=merged,
                        hand_point=hand_point_qa,
                        hand_bbox=hand_bbox_qa,
                        frame_shape=frame.shape,
                        language=q_lang,
                        perspective_self=(args.perspective == "self"),
                        drink_hints=args.assistant_mode,
                        demo_detection_fallback=used_snap,
                    )
                    if not reply:
                        reply = "我在，请再说一遍你的问题。" if q_lang == "zh" else "I'm here, please repeat your question."
                    runtime_state["status"] = f"问答：{reply}" if q_lang == "zh" else f"QnA: {reply}"
                    voice_engine.send_answer(reply, q_lang)
            elif not use_voice_engine and args.assistant_mode and pending_utterances:
                utterance = pending_utterances.pop(0)
                session_lang = runtime_state.get("session_lang", "")
                reply_lang = (
                    session_lang
                    if session_lang in {"zh", "en"}
                    else _resolve_reply_lang(args.lang, _infer_lang_from_text(utterance))
                )
                _prune_recent_seen(runtime_state["recent_seen"], now_ts, args.memory_ttl)
                merged, used_snap = _build_merged_for_qa(
                    scene_detections,
                    runtime_state["recent_seen"],
                    now_ts,
                    args.memory_ttl,
                    runtime_state.get("scene_snapshot_dets"),
                    float(runtime_state.get("scene_snapshot_ts", 0.0)),
                    frame_shape=frame.shape,
                )
                reply = _reply_scene_query(
                    utterance=utterance,
                    detections=merged,
                    hand_point=hand_point_qa,
                    hand_bbox=hand_bbox_qa,
                    frame_shape=frame.shape,
                    language=reply_lang,
                    perspective_self=(args.perspective == "self"),
                    drink_hints=args.assistant_mode,
                    demo_detection_fallback=used_snap,
                )
                if reply:
                    runtime_state["status"] = f"问答：{reply}" if reply_lang == "zh" else f"QnA: {reply}"
                    _speak_and_gate(reply, speech, voice_listener, runtime_state)
                else:
                    fallback = (
                        "我在，请再说一遍你的问题。"
                        if reply_lang == "zh"
                        else "I'm here, please repeat your question."
                    )
                    runtime_state["status"] = f"问答：{fallback}" if reply_lang == "zh" else f"QnA: {fallback}"
                    _speak_and_gate(fallback, speech, voice_listener, runtime_state)

            if args.assistant_mode:
                recent_draw = _recent_to_list(
                    runtime_state["recent_seen"], now_ts, args.memory_ttl
                )
                draw_dets = _draw_dets_merge_current_and_memory(
                    list(scene_detections), recent_draw, frame.shape,
                )
                if not draw_dets:
                    draw_dets = recent_draw
                if draw_dets:
                    for sd in draw_dets:
                        draw_object(frame, sd)
                else:
                    draw_object(frame, detection)
            else:
                draw_object(frame, detection)
            draw_hand(frame, hand_state)

            if object_point is not None and hand_point is not None:
                cv2.line(frame, hand_point, object_point, (0, 255, 255), 2)

            fps = 1.0 / max(1e-6, time.perf_counter() - t0)
            draw_status(
                frame,
                guidance_output.text,
                guidance_output.distance_px,
                fps,
                mode="webcam",
                flip=ui_state["flip"],
                rotate=ui_state["rotate"],
            )
            ui_state["rects"] = _draw_webcam_controls(
                frame,
                ui_state["flip"],
                ui_state["rotate"],
                ptt_mode=ui_state["ptt_mode"],
                ptt_on=ptt_enabled,
            )
            if args.voice_control:
                tip = (
                    f"Voice ON | target={runtime_state['target_label']} | status={runtime_state['status']}"
                    if runtime_state["status"]
                    else f"Voice ON | target={runtime_state['target_label']}"
                )
                cv2.putText(
                    frame,
                    tip[:1000],
                    (18, 82),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    (255, 220, 120),
                    1,
                    cv2.LINE_AA,
                )
            cv2.imshow(window_name, frame)

            if log_writer is not None:
                log_writer.writerow(
                    [
                        frame_id,
                        f"{time.time():.3f}",
                        int(detection is not None),
                        int(hand_state is not None),
                        "" if guidance_output.distance_px is None else f"{guidance_output.distance_px:.2f}",
                        guidance_output.text,
                        f"{fps:.2f}",
                    ]
                )

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("f"):
                ui_state["flip"] = _cycle_option(FLIP_OPTIONS, ui_state["flip"])
            if key == ord("t"):
                ui_state["rotate"] = _cycle_option(ROTATE_OPTIONS, ui_state["rotate"])
            if key == ord("p"):
                ui_state["ptt_mode"] = _cycle_option(PTT_OPTIONS, ui_state["ptt_mode"])
            if key == ord(" "):
                if ui_state["ptt_mode"] == "hold":
                    ptt_hold_until = time.time() + args.ptt_window
                elif ui_state["ptt_mode"] == "toggle":
                    ptt_toggle_on = not ptt_toggle_on
            if runtime_state["quit"]:
                break

            frame_id += 1
            if args.max_frames > 0 and frame_id >= args.max_frames:
                break
    finally:
        cap.release()
        if hand_tracker is not None:
            hand_tracker.close()
        speech.close()
        voice_listener.close()
        if voice_engine is not None:
            voice_engine.close()
        if log_fp is not None:
            log_fp.close()
        cv2.destroyAllWindows()


def run_synthetic(args: argparse.Namespace, cfg: DemoConfig) -> None:
    scene = SyntheticScene(cfg.frame_width, cfg.frame_height)
    guidance = GuidanceEngine(
        x_deadzone_px=cfg.x_deadzone_px,
        y_deadzone_px=cfg.y_deadzone_px,
        reach_distance_px=cfg.reach_distance_px,
        grasp_distance_px=cfg.grasp_distance_px,
        language=args.lang,
    )
    speech = SpeechEngine(
        enabled=not args.no_speech,
        cooldown_s=cfg.speech_cooldown_s,
        language=args.lang,
    )
    log_fp, log_writer = init_csv_logger(args.log_file)

    frame_id = 0
    try:
        while True:
            t0 = time.perf_counter()
            frame, hand_point, object_point = scene.render()
            guidance_output = guidance.generate(hand_point, object_point)
            speech.maybe_speak(guidance_output.text)

            cv2.line(frame, hand_point, object_point, (0, 255, 255), 2)
            cv2.putText(
                frame,
                "Synthetic mode controls: W/A/S/D move hand, R reset target",
                (18, cfg.frame_height - 42),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (230, 230, 230),
                1,
                cv2.LINE_AA,
            )

            fps = 1.0 / max(1e-6, time.perf_counter() - t0)
            draw_status(frame, guidance_output.text, guidance_output.distance_px, fps, mode="synthetic")
            cv2.imshow("Vision-Assisted Grasping Demo", frame)

            if log_writer is not None:
                log_writer.writerow(
                    [
                        frame_id,
                        f"{time.time():.3f}",
                        1,
                        1,
                        f"{guidance_output.distance_px:.2f}" if guidance_output.distance_px is not None else "",
                        guidance_output.text,
                        f"{fps:.2f}",
                    ]
                )

            key = cv2.waitKey(30) & 0xFF
            if key == ord("q"):
                break
            scene.update(key)

            frame_id += 1
            if args.max_frames > 0 and frame_id >= args.max_frames:
                break
    finally:
        speech.close()
        if log_fp is not None:
            log_fp.close()
        cv2.destroyAllWindows()


def main() -> None:
    args = build_arg_parser().parse_args()
    cfg = DemoConfig()

    if args.mode == "webcam":
        run_webcam(args, cfg)
    else:
        run_synthetic(args, cfg)


if __name__ == "__main__":
    main()
