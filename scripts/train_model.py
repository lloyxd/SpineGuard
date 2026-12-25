"""Train the SpineGuard YOLOv11 multi-box posture detection model.

Usage:
    python scripts/train_model.py
    python scripts/train_model.py --model yolo11s.pt --epochs 60 --batch 16
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SpineGuard YOLO posture model.")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/yolo_dataset/data.yaml"),
        help="Path to YOLO data.yaml",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolo11s.pt",
        help="Pretrained YOLO checkpoint (default: yolo11s.pt)",
    )
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--project", type=str, default="runs/spineguard")
    parser.add_argument("--name", type=str, default="yolo11s_posture")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.data.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {args.data}")

    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Training {args.model} on device={device} ({torch.cuda.get_device_name(0) if device == 0 else 'CPU'})")

    project_dir = str(Path(args.project).resolve())
    model = YOLO(args.model)
    results = model.train(
        data=str(args.data.resolve()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        device=device,
        project=project_dir,
        name=args.name,
        exist_ok=True,
        workers=4,
        # Preserve fixed-camera spatial cues (frame height & desk edge) while
        # strongly augmenting hue/saturation/brightness for shirt & lighting invariance.
        mosaic=0.0,
        mixup=0.0,
        degrees=3.0,
        translate=0.04,
        scale=0.08,
        fliplr=0.5,
        flipud=0.0,
        hsv_h=0.08,
        hsv_s=0.70,
        hsv_v=0.45,
        erasing=0.05,
        verbose=True,
    )

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    print(f"\nTraining complete. Best weights: {best_pt}")

    # Run validation with best weights and export metrics summary
    best_model = YOLO(str(best_pt))
    metrics = best_model.val(data=str(args.data.resolve()), imgsz=args.imgsz, device=device)

    summary = {
        "best_weights": str(best_pt.resolve()),
        "map50": round(float(metrics.box.map50), 4),
        "map50_95": round(float(metrics.box.map), 4),
        "precision": round(float(metrics.box.mp), 4),
        "recall": round(float(metrics.box.mr), 4),
        "per_class_ap50": {
            metrics.names[i]: round(float(ap), 4)
            for i, ap in zip(metrics.box.ap_class_index, metrics.box.ap50)
        },
    }
    summary_path = Path(results.save_dir) / "eval_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nValidation summary:")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
