from __future__ import annotations

import argparse
import csv
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate grasping demo session logs.")
    parser.add_argument("--log-file", default="demo/session_log.csv", help="Path to session CSV log.")
    parser.add_argument(
        "--grasp-threshold",
        type=float,
        default=70.0,
        help="Distance threshold (px) considered as successful reach.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    log_path = Path(args.log_file)
    if not log_path.exists():
        raise FileNotFoundError(f"Log file not found: {log_path}")

    with log_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        print("No rows found in log.")
        return

    total = len(rows)
    obj_detected = sum(int(r["object_detected"]) for r in rows)
    hand_detected = sum(int(r["hand_detected"]) for r in rows)

    distance_values = []
    for row in rows:
        value = row.get("distance_px", "").strip()
        if value:
            distance_values.append(float(value))

    avg_distance = sum(distance_values) / len(distance_values) if distance_values else None
    reach_index = next(
        (idx for idx, d in enumerate(distance_values) if d <= args.grasp_threshold),
        None,
    )

    print("==== Session Metrics ====")
    print(f"Total frames: {total}")
    print(f"Object detection rate: {obj_detected / total:.2%}")
    print(f"Hand detection rate: {hand_detected / total:.2%}")
    if avg_distance is not None:
        print(f"Average hand-object distance: {avg_distance:.2f}px")
    else:
        print("Average hand-object distance: N/A")

    if reach_index is None:
        print("Time-to-reach: not reached within this session.")
    else:
        print(f"Time-to-reach (first reach frame index): {reach_index}")


if __name__ == "__main__":
    main()
