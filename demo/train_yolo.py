"""
Train YOLOv8 on a custom dataset (e.g. labubu).

You must prepare labeled images first — see docs/LABUBU_YOLO.md.

Example (from repository root):

  python demo/train_yolo.py --data datasets/labubu/data.yaml

若在 Windows 上训练时出现 OpenCV imdecode Insufficient memory，请保持默认
``--workers``（脚本在 Windows 上默认 0），或减小 ``--batch``。

Requires: pip install ultralytics
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _default_workers() -> int:
    """Windows + 多进程 DataLoader + OpenCV 解码大图时容易 RAM 爆；默认单进程更稳。"""
    return 0 if sys.platform == "win32" else 8


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLOv8 (Ultralytics) for custom classes.")
    parser.add_argument(
        "--data",
        type=str,
        required=True,
        help="Path to data.yaml (e.g. datasets/labubu/data.yaml)",
    )
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="Base checkpoint")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16, help="Use -1 for auto")
    parser.add_argument("--device", type=str, default="", help="e.g. 0 or cpu (empty = auto)")
    parser.add_argument(
        "--workers",
        type=int,
        default=-1,
        help="DataLoader 进程数；-1 表示自动（Windows 默认 0，其它系统默认 8）",
    )
    parser.add_argument("--project", type=str, default="runs/detect")
    parser.add_argument("--name", type=str, default="train")
    args = parser.parse_args()

    data_path = Path(args.data).resolve()
    if not data_path.is_file():
        raise SystemExit(f"data.yaml not found: {data_path}")

    try:
        from ultralytics import YOLO  # type: ignore
    except ImportError as exc:
        raise SystemExit("Install ultralytics: pip install ultralytics") from exc

    train_kw: dict = {
        "data": str(data_path),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "project": args.project,
        "name": args.name,
    }
    if args.batch > 0:
        train_kw["batch"] = args.batch
    if args.device.strip():
        train_kw["device"] = args.device.strip()

    workers = _default_workers() if args.workers < 0 else args.workers
    train_kw["workers"] = max(0, workers)

    model = YOLO(args.model)
    results = model.train(**train_kw)
    save = getattr(results, "save_dir", None) or (Path(args.project) / args.name)
    print(f"\nDone. Best weights: {Path(str(save)) / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
