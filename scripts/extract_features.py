"""Extract pose keypoints, object detections, and lighting/motion stats for all raw frames.

Saves structured metadata to data/extracted_features.json for calibration,
subagent auditing, and YOLO dataset generation.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO


KEYPOINT_NAMES = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]

# COCO object classes of interest
OBJ_CLASSES = {
    0: "person",
    39: "bottle",
    40: "wine_glass",
    41: "cup",
    67: "cell_phone",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract pose and object features.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("data/extracted_features.json"))
    parser.add_argument("--pose-model", type=str, default="yolo11m-pose.pt")
    parser.add_argument("--det-model", type=str, default="yolo11m.pt")
    parser.add_argument("--batch-size", type=int, default=32)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    images = sorted(args.raw_dir.glob("*.jpg"))
    if not images:
        raise FileNotFoundError(f"No .jpg images found in {args.raw_dir}")

    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Found {len(images)} images. Running on device={device}")

    pose_model = YOLO(args.pose_model)
    det_model = YOLO(args.det_model)

    t0 = time.time()
    records: list[dict] = []
    prev_small = None

    # Precompute brightness & motion diffs quickly
    img_stats: list[dict] = []
    for idx, img_path in enumerate(images, start=1):
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (64, 48), interpolation=cv2.INTER_AREA).astype(np.float32)
        diff = 0.0 if prev_small is None else float(np.mean(np.abs(small - prev_small)))
        prev_small = small
        img_stats.append(
            {
                "index": idx,
                "filename": img_path.name,
                "width": w,
                "height": h,
                "brightness": round(float(gray.mean()), 2),
                "contrast": round(float(gray.std()), 2),
                "frame_diff": round(diff, 2),
            }
        )

    print(f"Computed image stats in {time.time() - t0:.1f}s. Running pose + object detection...")

    batch_size = args.batch_size
    for start in range(0, len(images), batch_size):
        batch_paths = [str(p) for p in images[start : start + batch_size]]
        pose_results = pose_model.predict(
            batch_paths,
            imgsz=640,
            conf=0.20,
            device=device,
            verbose=False,
        )
        det_results = det_model.predict(
            batch_paths,
            imgsz=640,
            conf=0.18,
            classes=list(OBJ_CLASSES.keys()),
            device=device,
            verbose=False,
        )

        for offset, (p_res, d_res) in enumerate(zip(pose_results, det_results)):
            stat = img_stats[start + offset]

            # Primary person from pose model (largest area * conf)
            person_box = None
            person_conf = 0.0
            keypoints: dict[str, list[float]] = {}

            if p_res.boxes is not None and len(p_res.boxes) > 0:
                boxes_xyxy = p_res.boxes.xyxy.cpu().numpy()
                confs = p_res.boxes.conf.cpu().numpy()
                kpts_data = p_res.keypoints.data.cpu().numpy()  # (N, 17, 3)

                best_i = int(
                    np.argmax(
                        [
                            (b[2] - b[0]) * (b[3] - b[1]) * c
                            for b, c in zip(boxes_xyxy, confs)
                        ]
                    )
                )
                person_box = [round(float(v), 2) for v in boxes_xyxy[best_i]]
                person_conf = round(float(confs[best_i]), 4)
                for k_i, k_name in enumerate(KEYPOINT_NAMES):
                    x, y, kc = kpts_data[best_i][k_i]
                    keypoints[k_name] = [
                        round(float(x), 2),
                        round(float(y), 2),
                        round(float(kc), 4),
                    ]

            # Object detections (person cross-check + bottle/cup/phone)
            objects: list[dict] = []
            det_person_conf = 0.0
            if d_res.boxes is not None and len(d_res.boxes) > 0:
                d_boxes = d_res.boxes.xyxy.cpu().numpy()
                d_confs = d_res.boxes.conf.cpu().numpy()
                d_clss = d_res.boxes.cls.cpu().numpy().astype(int)
                for b, c, cl in zip(d_boxes, d_confs, d_clss):
                    cname = OBJ_CLASSES.get(int(cl), str(cl))
                    if cname == "person":
                        det_person_conf = max(det_person_conf, float(c))
                    else:
                        objects.append(
                            {
                                "class": cname,
                                "conf": round(float(c), 4),
                                "bbox": [round(float(v), 2) for v in b],
                            }
                        )

            records.append(
                {
                    **stat,
                    "person_conf": person_conf,
                    "det_person_conf": round(det_person_conf, 4),
                    "person_box": person_box,
                    "keypoints": keypoints,
                    "objects": objects,
                }
            )

        done = min(start + batch_size, len(images))
        if done % 320 == 0 or done == len(images):
            print(f"Processed {done}/{len(images)} frames ({time.time() - t0:.1f}s)")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"count": len(records), "frames": records}, indent=2),
        encoding="utf-8",
    )
    print(f"Saved features to {args.output} in {time.time() - t0:.1f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
