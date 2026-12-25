"""Auto-box contrastive hard-case images with YOLO11m-Pose and merge into data/yolo_dataset.

Uses contiguous 80/20 time-block splitting per hard-case category and oversamples
training hard cases (default 2x) so the fine-tuned model cleanly learns the exact
elbow-on-table vs elbow-off-table boundary across shirts and arm angles.

Usage:
    python scripts/add_hard_cases.py
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_yolo_dataset import (
    build_elbow_box,
    build_person_box,
    draw_preview,
    link_or_copy,
    xyxy_to_yolo,
)
from extract_features import KEYPOINT_NAMES, OBJ_CLASSES
from score_config import CLASS_TO_ID, compute_posture_score


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Auto-box and merge hard-case images.")
    parser.add_argument("--hard-dir", type=Path, default=Path("data/hard_cases"))
    parser.add_argument("--yolo-dir", type=Path, default=Path("data/yolo_dataset"))
    parser.add_argument("--train-repeat", type=int, default=2, help="Oversampling factor for hard-case train frames")
    return parser.parse_args()


def extract_pose_and_objs(paths: list[Path], device) -> list[dict]:
    pose_model = YOLO("yolo11m-pose.pt")
    det_model = YOLO("yolo11m.pt")
    feats: list[dict] = []

    batch_size = 32
    for start in range(0, len(paths), batch_size):
        chunk = paths[start : start + batch_size]
        str_paths = [str(p) for p in chunk]
        p_res_list = pose_model.predict(str_paths, imgsz=640, conf=0.20, device=device, verbose=False)
        d_res_list = det_model.predict(
            str_paths, imgsz=640, conf=0.18, classes=list(OBJ_CLASSES.keys()), device=device, verbose=False
        )

        for p, p_res, d_res in zip(chunk, p_res_list, d_res_list):
            h, w = p_res.orig_shape
            person_box = None
            keypoints: dict[str, list[float]] = {}
            if p_res.boxes is not None and len(p_res.boxes) > 0:
                boxes_xyxy = p_res.boxes.xyxy.cpu().numpy()
                confs = p_res.boxes.conf.cpu().numpy()
                kpts_data = p_res.keypoints.data.cpu().numpy()
                best_i = int(
                    np.argmax([(b[2] - b[0]) * (b[3] - b[1]) * c for b, c in zip(boxes_xyxy, confs)])
                )
                person_box = [round(float(v), 2) for v in boxes_xyxy[best_i]]
                for k_i, k_name in enumerate(KEYPOINT_NAMES):
                    x, y, kc = kpts_data[best_i][k_i]
                    keypoints[k_name] = [round(float(x), 2), round(float(y), 2), round(float(kc), 4)]

            objs = []
            if d_res.boxes is not None and len(d_res.boxes) > 0:
                for b, c, cl in zip(
                    d_res.boxes.xyxy.cpu().numpy(),
                    d_res.boxes.conf.cpu().numpy(),
                    d_res.boxes.cls.cpu().numpy().astype(int),
                ):
                    cname = OBJ_CLASSES.get(int(cl), str(cl))
                    if cname != "person":
                        objs.append({"class": cname, "conf": round(float(c), 4), "bbox": [round(float(v), 2) for v in b]})

            feats.append(
                {
                    "path": p,
                    "filename": p.name,
                    "width": w,
                    "height": h,
                    "person_box": person_box,
                    "keypoints": keypoints,
                    "objects": objs,
                }
            )
    return feats


def is_actively_drinking(feat: dict) -> bool:
    """Distinguish active bottle/cup drinking frames from tail frames after setting bottle down."""
    obj_names = {o["class"] for o in feat["objects"]}
    if "bottle" in obj_names or "cup" in obj_names or "wine_glass" in obj_names:
        return True
    k = feat["keypoints"]
    for wn in ("left_wrist", "right_wrist"):
        w = k.get(wn)
        if w and w[2] >= 0.25 and w[1] < feat["height"] * 0.78:
            return True
    return False


def main() -> int:
    args = parse_args()
    device = 0 if torch.cuda.is_available() else "cpu"

    # Remove any previously injected hard-case files before regenerating cleanly
    for split in ("train", "val"):
        for p in (args.yolo_dir / "images" / split).glob("hc*.jpg"):
            p.unlink()
        for p in (args.yolo_dir / "labels" / split).glob("hc*.txt"):
            p.unlink()

    modes = ["good_posture", "both_elbows", "left_elbow", "right_elbow", "good_drinking"]
    all_paths: list[tuple[str, Path]] = []
    for m in modes:
        for p in sorted((args.hard_dir / m).glob("*.jpg")):
            all_paths.append((m, p))

    if not all_paths:
        raise FileNotFoundError(f"No hard-case images found in {args.hard_dir}")

    print(f"Extracting pose keypoints for {len(all_paths)} hard-case frames on device={device}...")
    feats = extract_pose_and_objs([p for _, p in all_paths], device)

    # Group back by mode for contiguous 80/20 time-block splitting
    by_mode: dict[str, list[dict]] = {m: [] for m in modes}
    for (m, _), feat in zip(all_paths, feats):
        by_mode[m].append(feat)

    preview_dir = Path("data/hard_cases_preview")
    preview_dir.mkdir(parents=True, exist_ok=True)

    split_counts = Counter()
    class_counts = Counter()
    qa_picks: list[Path] = []

    for m in modes:
        items = by_mode[m]
        n = len(items)
        # Contiguous 20% block from 60%..80% goes to validation
        val_start = int(n * 0.60)
        val_end = int(n * 0.80)

        mode_previews: list[Path] = []
        for idx, feat in enumerate(items):
            split = "val" if (val_start <= idx < val_end) else "train"
            w, h = feat["width"], feat["height"]

            boxes: list[dict] = []
            if m == "good_posture":
                status = "good_posture"
                boxes.append({"class": "good_posture", "class_id": CLASS_TO_ID["good_posture"], "bbox": build_person_box(feat)})
            elif m == "good_drinking":
                if is_actively_drinking(feat):
                    status = "good_drinking"
                    boxes.append({"class": "good_drinking", "class_id": CLASS_TO_ID["good_drinking"], "bbox": build_person_box(feat)})
                else:
                    status = "good_posture"
                    boxes.append({"class": "good_posture", "class_id": CLASS_TO_ID["good_posture"], "bbox": build_person_box(feat)})
            elif m == "both_elbows":
                status = "bad"
                boxes.append({"class": "bad_elbow_on_table", "class_id": CLASS_TO_ID["bad_elbow_on_table"], "bbox": build_elbow_box(feat, "left")})
                boxes.append({"class": "bad_elbow_on_table", "class_id": CLASS_TO_ID["bad_elbow_on_table"], "bbox": build_elbow_box(feat, "right")})
            elif m == "left_elbow":
                status = "bad"
                boxes.append({"class": "bad_elbow_on_table", "class_id": CLASS_TO_ID["bad_elbow_on_table"], "bbox": build_elbow_box(feat, "left")})
            elif m == "right_elbow":
                status = "bad"
                boxes.append({"class": "bad_elbow_on_table", "class_id": CLASS_TO_ID["bad_elbow_on_table"], "bbox": build_elbow_box(feat, "right")})

            yolo_lines = [f"{b['class_id']} {xyxy_to_yolo(b['bbox'], w, h)}" for b in boxes]
            yolo_txt = "\n".join(yolo_lines) + "\n"

            repeats = args.train_repeat if split == "train" else 1
            for rep in range(repeats):
                prefix = "" if rep == 0 else f"hc_r{rep}_"
                fname = f"{prefix}{feat['filename']}"
                dst_img = args.yolo_dir / "images" / split / fname
                dst_lbl = args.yolo_dir / "labels" / split / (Path(fname).stem + ".txt")
                link_or_copy(feat["path"], dst_img)
                dst_lbl.write_text(yolo_txt, encoding="utf-8")
                split_counts[split] += 1
                for b in boxes:
                    class_counts[f"{split}:{b['class']}"] += 1

            # Draw preview for 3 samples per mode
            if idx in (n // 5, n // 2, (4 * n) // 5):
                score = compute_posture_score([b["class"] for b in boxes], person_present=True)
                p_out = preview_dir / feat["filename"]
                draw_preview(feat["path"], boxes, score, status, p_out)
                mode_previews.append(p_out)

        qa_picks.extend(mode_previews[:3])

    # Render 5x3 QA contact sheet of boxed hard cases
    cw, ch = 320, 240
    canvas = np.full((5 * ch, 3 * cw, 3), 20, dtype=np.uint8)
    for i, p in enumerate(qa_picks[:15]):
        rr, cc = i // 3, i % 3
        im = cv2.resize(cv2.imread(str(p)), (cw, ch))
        canvas[rr * ch : (rr + 1) * ch, cc * cw : (cc + 1) * cw] = im
    cv2.imwrite("data/hard_cases_boxed_qa.jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

    print("Merged hard cases into YOLO dataset:")
    print("  Added entries by split:", dict(split_counts))
    print("  Added boxes:", dict(class_counts))
    print("  Saved QA grid: data/hard_cases_boxed_qa.jpg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
