from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import cv2

from detectors import YOLOObjectDetector, dominant_color
from voice_engine import VoiceInteractionEngine

_OBJECT_ALIASES = {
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
    "coke": ["可乐", "可口可乐", "可乐罐", "可口可乐罐", "coke", "cola", "coca cola"],
    "fanta": ["芬达", "分答", "fanta"],
    "sprite": ["雪碧", "sprite"],
    "lays_crisps": ["乐事", "乐事薯片", "乐视薯片", "乐氏薯片", "lays"],
    "shuyuan_crisps": ["薯愿", "shuyuan"],
    "yangleduo_milk": ["养乐多", "yakult", "yangleduo"],
}

_LABEL_ZH = {
    "coca_cola_can": "可口可乐罐",
    "pepsi_cola_can": "百事可乐罐",
    "fanta_can": "芬达罐",
    "sprite_can": "雪碧罐",
    "lays_crisps": "乐事薯片",
    "shuyuan_crisps": "薯愿薯片",
    "yangleduo_milk": "养乐多",
    "wanglaoji_can": "王老吉",
    "redbull_can": "红牛",
    "dongpeng": "东鹏",
}

_TARGET_ZH = {
    "labubu": "拉布布",
    "coke": "可乐",
    "fanta": "芬达",
    "sprite": "雪碧",
    "lays_crisps": "乐事薯片",
    "shuyuan_crisps": "薯愿薯片",
    "yangleduo_milk": "养乐多",
}


def _canon_from_detlabel(label: str) -> str:
    low = (label or "").lower().strip()
    if "labubu" in low or "labubiu" in low or "labiubiu" in low:
        return "labubu"
    if "coca_cola" in low or low in {"coke", "cola"}:
        return "coke"
    if "fanta" in low:
        return "fanta"
    if "sprite" in low:
        return "sprite"
    if "lays" in low:
        return "lays_crisps"
    if "shuyuan" in low:
        return "shuyuan_crisps"
    if "yangleduo" in low or "yakult" in low:
        return "yangleduo_milk"
    return low


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Snapshot photo recognition mode (standalone).")
    p.add_argument("--model", required=True, help="Path to YOLO weights (.pt/.onnx).")
    p.add_argument("--data-yaml", default="", help="Optional data yaml (unused here, kept for parity).")
    p.add_argument("--camera-id", type=int, default=0)
    p.add_argument("--source-url", default="", help="Phone camera stream URL, e.g. http://ip:4747/video")
    p.add_argument("--flip", choices=["none", "horizontal", "vertical", "both"], default="none")
    p.add_argument("--rotate", choices=["0", "90", "180", "270"], default="0")
    p.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold.")
    p.add_argument("--lang", choices=["zh", "en"], default="zh")
    p.add_argument("--voice-control", action="store_true")
    p.add_argument("--vosk-model", default="", help="Path to Chinese Vosk model.")
    p.add_argument("--vosk-model-en", default="", help="Path to English Vosk model.")
    p.add_argument("--wake-word", default="小助理,hello")
    p.add_argument("--snapshot-save-dir", default="demo/snapshots")
    p.add_argument("--trigger", default="请你识别前方物体", help="Main trigger phrase for snapshot detect.")
    p.add_argument("--snapshot-burst", type=int, default=3, help="How many frames to capture per query.")
    p.add_argument("--snapshot-vote-min", type=int, default=2, help="Min frames a class must appear in to be reported.")
    return p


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


def _is_snapshot_trigger(text: str) -> bool:
    t = (text or "").lower().replace(" ", "")
    zh = [
        "请你识别前方物体",
        "识别前方物体",
        "拍照识别",
        "拍一张照识别",
        "拍照看前面有什么",
        "前面有什么",
        "前方有什么",
        "我前面有什么",
        "我前方有什么",
        "看前面有什么",
        "看看前面有什么",
        "前面有啥",
        "前方有啥",
    ]
    en = [
        "takeaphotoanddetect",
        "snapshotdetect",
        "photoidentify",
        "detectfromphoto",
        "whatisinfront",
        "whatdoyousee",
    ]
    return any(x in t for x in zh) or any(x in t for x in en)


def _extract_target(text: str) -> str:
    t = (text or "").lower().replace(" ", "")
    for k, ws in _OBJECT_ALIASES.items():
        for w in ws:
            if w.lower().replace(" ", "") in t:
                return k
    return ""


def _is_where_query(text: str) -> bool:
    t = (text or "").lower().replace(" ", "")
    return ("在哪" in t or "哪里" in t or "where" in t) and bool(_extract_target(text))


def _is_pick_confirm_query(text: str) -> bool:
    t = (text or "").lower().replace(" ", "")
    zh = (
        ("我拿的是" in t or "拿的是" in t or "我拿这个是" in t or "我拿到的是" in t or "拿到的是" in t)
        and ("吗" in t or "么" in t or "对吗" in t or "对不对" in t or "是不是" in t)
    )
    en = "amiholding" in t or "didipick" in t or "isit" in t
    return (zh or en) and bool(_extract_target(text))


def _matches_target(det_label: str, target: str) -> bool:
    low = det_label.lower()
    if target == "labubu":
        return ("labubu" in low) or ("labubiu" in low) or ("labiubiu" in low)
    if target in low:
        return True
    if target == "coke":
        return "coca_cola" in low or low == "cola"
    if target == "fanta":
        return "fanta" in low
    if target == "sprite":
        return "sprite" in low
    if target == "lays_crisps":
        return "lays" in low or "crisps" in low
    if target == "shuyuan_crisps":
        return "shuyuan" in low
    if target == "yangleduo_milk":
        return "yangleduo" in low or "yakult" in low
    return False


def _left_right_from_bottom_center(center: tuple[int, int], frame_shape) -> str:
    h, w = frame_shape[:2]
    bx = w / 2.0
    x = center[0]
    if abs(x - bx) < w * 0.08:
        return "正前方"
    return "右侧" if x > bx else "左侧"


def _clock_from_bottom_center(center: tuple[int, int], frame_shape) -> str:
    h, w = frame_shape[:2]
    bx, by = w / 2.0, h - 1.0
    dx = center[0] - bx
    dy = by - center[1]
    # 与“正前方”语义一致：底边中点正前区域统一按 12 点方向。
    if abs(dx) < w * 0.08:
        return "12点钟方向"
    angle = (math.degrees(math.atan2(dx, dy)) + 360.0) % 360.0
    hour = int((angle + 15) // 30) % 12
    if hour == 0:
        hour = 12
    return f"{hour}点钟方向"


def _reply_from_detections(dets, is_zh: bool) -> str:
    if not dets:
        return "拍照完成，但没识别到目标物体。" if is_zh else "Snapshot done, no target objects detected."
    # simple unique labels by confidence
    dets = sorted(dets, key=lambda d: d.confidence, reverse=True)
    labels = []
    seen = set()
    for d in dets:
        lb = d.label.lower().strip()
        if lb in seen:
            continue
        seen.add(lb)
        if is_zh:
            labels.append(_LABEL_ZH.get(lb, d.label))
        else:
            labels.append(d.label)
        if len(labels) >= 8:
            break
    if is_zh:
        return "拍照识别到：" + "，".join(labels) + "。"
    return "Snapshot detects: " + ", ".join(labels) + "."


def _capture_burst(cap, args, fallback_frame):
    frames = []
    n = max(1, int(args.snapshot_burst))
    for _ in range(n):
        ok, fr = cap.read()
        if not ok:
            if fallback_frame is not None:
                frames.append(fallback_frame.copy())
            continue
        fr = transform_frame(fr, args.flip, args.rotate)
        frames.append(fr)
        time.sleep(0.03)
    if not frames and fallback_frame is not None:
        frames = [fallback_frame.copy()]
    return frames


def _aggregate_burst_detections(frames, detector):
    all_dets = []
    vote_count = {}
    best_by_canon = {}
    for fr in frames:
        dets = detector.detect_all(fr)
        seen_in_frame = set()
        for d in dets:
            canon = _canon_from_detlabel(d.label)
            if canon not in seen_in_frame:
                vote_count[canon] = vote_count.get(canon, 0) + 1
                seen_in_frame.add(canon)
            prev = best_by_canon.get(canon)
            if prev is None or d.confidence > prev.confidence:
                best_by_canon[canon] = d
        all_dets.extend(dets)
    return all_dets, vote_count, best_by_canon


def _reply_where(dets, target: str, frame_shape, is_zh: bool) -> str:
    hits = [d for d in dets if _matches_target(d.label, target)]
    target_name = _TARGET_ZH.get(target, target) if is_zh else target
    if not hits:
        if is_zh:
            return f"拍照后暂时没有看到{target_name}。"
        return f"Snapshot cannot find {target}."
    best = max(hits, key=lambda d: d.confidence)
    lr = _left_right_from_bottom_center(best.center, frame_shape)
    clk = _clock_from_bottom_center(best.center, frame_shape)
    h, w = frame_shape[:2]
    bx, by = w / 2.0, h - 1.0
    px_dist = math.hypot(best.center[0] - bx, best.center[1] - by)
    # 以底边中点到目标中心的像素距离换算粗略米数（演示用近似）。
    rel = px_dist / max(1.0, math.hypot(w / 2.0, h))
    dist_m = 0.3 + 1.6 * min(1.0, rel)
    if is_zh:
        return f"{target_name}在{lr}，大约{clk}，距离大概{dist_m:.1f}米。"
    return f"{target} is at {clk}, on the {lr}."


def _reply_pick_confirm(
    dets,
    target: str,
    frame_shape,
    is_zh: bool,
    *,
    prev_canon_set: set[str] | None = None,
) -> str:
    hits = [d for d in dets if _matches_target(d.label, target)]
    target_name = _TARGET_ZH.get(target, target) if is_zh else target
    in_prev = (prev_canon_set is not None and target in prev_canon_set)
    if not hits:
        # 给出“看到的是啥”，避免只说“没有可乐”导致体验差
        if dets:
            best_other = max(dets, key=lambda d: d.confidence)
            other_name = _LABEL_ZH.get(best_other.label.lower(), best_other.label) if is_zh else best_other.label
            if is_zh:
                if in_prev:
                    return f"这次拍照没看到{target_name}，但它在第一次物体列表里。可能被手遮挡或角度变化。当前更像是{other_name}。"
                return f"这张照片里没看到{target_name}，我更像看到的是{other_name}。"
            return f"I cannot see {target}. It looks more like {best_other.label}."
        if is_zh:
            if in_prev:
                return f"这次拍照没看到{target_name}，但它在第一次列表里，可能被遮挡。请把物体正面朝向镜头再试一次。"
            return f"这张照片里没看到{target_name}，我判断你拿的不是它。"
        return f"I cannot see {target} in this snapshot. Likely not it."
    h, w = frame_shape[:2]
    cx, cy = w / 2.0, h / 2.0
    # 拿在手里通常更靠画面中心，优先中心+置信度综合得分
    best = max(
        hits,
        key=lambda d: (d.confidence - 0.001 * math.hypot(d.center[0] - cx, d.center[1] - cy)),
    )
    if is_zh:
        return f"是的，你拿的是{target_name}。"
    return f"Yes. You are holding {target}."


def _zh_name_for_canon(canon: str) -> str:
    return _TARGET_ZH.get(canon, _LABEL_ZH.get(canon, canon))


def _build_dynamic_prompt_from_memory(is_zh: bool, first_set: set[str]) -> str:
    if not is_zh:
        if not first_set:
            return "I'm here, please speak. You can ask: what is in front, where is an object, or am I holding object X."
        names = ", ".join(sorted(first_set)[:3])
        return f"I'm here. Try asking: where is {names}, or am I holding <object>?"
    if not first_set:
        return "我在，请说。你可以说：前面有什么，某某在哪里，或我拿到的是某某吗。"
    names = [f"{_zh_name_for_canon(x)}在哪里" for x in sorted(first_set)[:3]]
    if len(names) == 1:
        return f"我在，请说。你可以问：{names[0]}，或者我拿到的是某某吗。"
    return "我在，请说。你可以问：" + "、".join(names[:-1]) + f"或{names[-1]}，或者我拿到的是某某吗。"


def main() -> None:
    args = build_arg_parser().parse_args()
    source = args.source_url.strip() if args.source_url.strip() else args.camera_id
    cap = cv2.VideoCapture(source)
    print(f"[Snapshot] opening source: {source}")
    if not cap.isOpened():
        raise SystemExit(f"[Snapshot] Cannot open source: {source}")

    detector = YOLOObjectDetector(
        target_label="any",
        target_labels=[],
        model_path=args.model,
        conf_threshold=args.conf,
        iou_threshold=0.5,
        class_names_file=None,
    )

    out_dir = Path(args.snapshot_save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    voice = None
    if args.voice_control:
        if not args.vosk_model.strip():
            raise SystemExit("--voice-control enabled but --vosk-model is empty")
        voice = VoiceInteractionEngine(
            vosk_model_path=args.vosk_model,
            vosk_model_en_path=args.vosk_model_en,
            wake_word=args.wake_word,
        )

    window = "Snapshot Recognition Mode (Q:quit, S:snapshot)"
    print("Snapshot mode started.")
    print(f"Trigger phrase: {args.trigger}")
    print(f"[Snapshot] flip={args.flip}, rotate={args.rotate}")
    print("[Snapshot] waiting for frames...")

    last_frame = None
    first_snapshot_canon_set: set[str] = set()
    first_snapshot_ts = 0.0
    scene_memory_dets = []
    scene_memory_shape = None
    read_fail_streak = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                read_fail_streak += 1
                if read_fail_streak in {1, 10, 30, 60}:
                    print(f"[Snapshot] frame read failed x{read_fail_streak}, retrying...")
                time.sleep(0.03)
                if read_fail_streak >= 300:
                    raise SystemExit("[Snapshot] No frames for too long. Check camera stream URL/network.")
                continue
            read_fail_streak = 0
            frame = transform_frame(frame, args.flip, args.rotate)
            last_frame = frame.copy()

            cv2.putText(
                frame,
                "Snapshot mode: say trigger phrase to capture",
                (16, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (240, 240, 240),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow(window, frame)

            if voice is not None:
                q = voice.pop_question()
                if q:
                    text, lang = q
                    is_zh = (lang == "zh")
                    shot_trigger = (
                        _is_snapshot_trigger(text)
                        or args.trigger.replace(" ", "") in text.replace(" ", "")
                    )
                    where_query = _is_where_query(text)
                    pick_query = _is_pick_confirm_query(text)
                    if shot_trigger or where_query or pick_query:
                        tgt = _extract_target(text)
                        # “X在哪里”直接使用上一次“前方识别”的记忆结果，不再重拍
                        if where_query and tgt:
                            if scene_memory_dets and scene_memory_shape is not None:
                                msg = _reply_where(scene_memory_dets, tgt, scene_memory_shape, is_zh)
                            else:
                                msg = (
                                    "我还没有前方识别结果。请先说：前面有什么。"
                                    if is_zh
                                    else "No scene memory yet. Say: what is in front first."
                                )
                            voice.send_answer(msg, lang)
                            continue

                        burst_frames = _capture_burst(cap, args, last_frame if last_frame is not None else frame)
                        snap = burst_frames[-1]
                        snap_name = out_dir / f"snapshot_{int(time.time() * 1000)}.jpg"
                        cv2.imwrite(str(snap_name), snap)
                        dets_all, vote_count, best_by_canon = _aggregate_burst_detections(burst_frames, detector)
                        keep = []
                        min_vote = max(1, int(args.snapshot_vote_min))
                        for canon, det in best_by_canon.items():
                            if vote_count.get(canon, 0) >= min_vote:
                                keep.append(det)
                        dets = keep if keep else list(best_by_canon.values())
                        for d in dets:
                            if not d.color:
                                d.color = dominant_color(snap, d.bbox)
                        canon_now = {_canon_from_detlabel(d.label) for d in dets}
                        if pick_query and tgt:
                            msg = _reply_pick_confirm(
                                dets,
                                tgt,
                                snap.shape,
                                is_zh,
                                prev_canon_set=first_snapshot_canon_set if first_snapshot_canon_set else None,
                            )
                        else:
                            msg = _reply_from_detections(dets, is_zh)
                            # 将“前方物体识别”作为第一快照记忆，供后续“我拿的是X吗”核实。
                            first_snapshot_canon_set = set(canon_now)
                            first_snapshot_ts = time.time()
                            scene_memory_dets = list(dets)
                            scene_memory_shape = snap.shape
                        print(f"[Snapshot] saved: {snap_name}")
                        if first_snapshot_canon_set:
                            print(f"[Snapshot] first-set@{int(first_snapshot_ts)}: {sorted(first_snapshot_canon_set)}")
                        voice.send_answer(msg, lang)
                    else:
                        msg = (
                            "请再说一遍。你可以说：前面有什么，某某在哪里，或我拿到的是某某吗。"
                            if is_zh
                            else "Please repeat. You can ask what is in front, where is X, or am I holding X."
                        )
                        voice.send_answer(msg, lang)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s") and last_frame is not None:
                snap_name = out_dir / f"snapshot_{int(time.time() * 1000)}.jpg"
                cv2.imwrite(str(snap_name), last_frame)
                dets = detector.detect_all(last_frame)
                msg = _reply_from_detections(dets, args.lang == "zh")
                print(msg, "| saved:", snap_name)
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if voice is not None:
            voice.close()


if __name__ == "__main__":
    main()
