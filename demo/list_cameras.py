from __future__ import annotations

import argparse
import time

import cv2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="List available camera indices.")
    parser.add_argument("--max-id", type=int, default=10, help="Maximum camera index to probe.")
    parser.add_argument(
        "--warmup-ms",
        type=int,
        default=400,
        help="Warmup wait per camera (milliseconds).",
    )
    return parser.parse_args()


def probe_camera(index: int, warmup_ms: int) -> tuple[bool, tuple[int, int] | None]:
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        cap.release()
        return False, None

    time.sleep(max(0, warmup_ms) / 1000.0)
    ok, frame = cap.read()
    if not ok or frame is None:
        cap.release()
        return False, None

    h, w = frame.shape[:2]
    cap.release()
    return True, (w, h)


def main() -> None:
    args = parse_args()
    found = []

    print("Scanning camera devices...")
    for i in range(args.max_id + 1):
        ok, resolution = probe_camera(i, args.warmup_ms)
        if ok:
            found.append((i, resolution))
            print(f"[OK] camera-id={i}, resolution={resolution[0]}x{resolution[1]}")
        else:
            print(f"[--] camera-id={i} not available")

    print("\nSummary:")
    if not found:
        print("No camera devices found.")
        return

    print("Available camera ids:", ", ".join(str(i) for i, _ in found))
    print("Use one id in app.py with --camera-id <id>")


if __name__ == "__main__":
    main()
