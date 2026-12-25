"""Merge all 10 Grok 4.7 visual audit shards with YOLO11m-Pose keypoints to build
the final multi-box YOLO dataset, posture scores (CSV/JSON), and visual previews.

Usage:
    python scripts/build_yolo_dataset.py
"""

from __future__ import annotations

import csv
import json
import math
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_config import (
    CLASS_COLORS_BGR,
    CLASS_NAMES,
    CLASS_TO_ID,
    compute_posture_score,
)
from validate_shard import expand_shard


def clamp_box(
    x1: float, y1: float, x2: float, y2: float, w: int, h: int, min_size: float = 24.0
) -> list[float]:
    x1 = max(0.0, min(float(w - 1), x1))
    y1 = max(0.0, min(float(h - 1), y1))
    x2 = max(0.0, min(float(w - 1), x2))
    y2 = max(0.0, min(float(h - 1), y2))
    if x2 - x1 < min_size:
        cx = 0.5 * (x1 + x2)
        x1 = max(0.0, cx - min_size / 2)
        x2 = min(float(w - 1), cx + min_size / 2)
    if y2 - y1 < min_size:
        cy = 0.5 * (y1 + y2)
        y1 = max(0.0, cy - min_size / 2)
        y2 = min(float(h - 1), cy + min_size / 2)
    return [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]


def kpt_valid(kpts: dict, name: str, min_conf: float = 0.22) -> tuple[float, float] | None:
    val = kpts.get(name)
    if val and len(val) == 3 and val[2] >= min_conf and (val[0] > 1 or val[1] > 1):
        return float(val[0]), float(val[1])
    return None


def build_person_box(feat: dict) -> list[float]:
    w, h = feat["width"], feat["height"]
    pb = feat.get("person_box")
    if pb and len(pb) == 4 and (pb[2] - pb[0]) > 40 and (pb[3] - pb[1]) > 60:
        return clamp_box(pb[0], pb[1], pb[2], pb[3], w, h)
    return [90.0, 10.0, 560.0, float(h - 2)]


def build_slouch_box(feat: dict) -> list[float]:
    """Box tightly enclosing the slouched upper body (head + shoulders + torso)."""
    w, h = feat["width"], feat["height"]
    pb = build_person_box(feat)
    k = feat.get("keypoints", {})

    ls = kpt_valid(k, "left_shoulder", 0.20)
    rs = kpt_valid(k, "right_shoulder", 0.20)
    nose = kpt_valid(k, "nose", 0.20)

    if ls and rs:
        sh_left_x = min(ls[0], rs[0])
        sh_right_x = max(ls[0], rs[0])
        sh_w = max(80.0, sh_right_x - sh_left_x)
        x1 = max(pb[0], sh_left_x - 0.28 * sh_w)
        x2 = min(pb[2], sh_right_x + 0.28 * sh_w)
    else:
        x1, x2 = pb[0], pb[2]

    y1 = pb[1]
    if nose and nose[1] - 85 < y1:
        y1 = max(0.0, nose[1] - 85)
    y2 = min(float(h - 2), max(pb[3], float(h - 20)))
    return clamp_box(x1, y1, x2, y2, w, h, min_size=80.0)


def build_elbow_box(feat: dict, image_side: str) -> list[float]:
    """Box tightly around the elbow resting on / touching the desk edge.

    image_side == 'left'  -> photo left (near cabinet) -> COCO right_elbow / right_shoulder
    image_side == 'right' -> photo right (near fan)    -> COCO left_elbow  / left_shoulder
    """
    w, h = feat["width"], feat["height"]
    k = feat.get("keypoints", {})
    pb = build_person_box(feat)

    if image_side == "left":
        elb = kpt_valid(k, "right_elbow", 0.20)
        sh = kpt_valid(k, "right_shoulder", 0.20)
        fallback_x = pb[0] + 65.0
    else:
        elb = kpt_valid(k, "left_elbow", 0.20)
        sh = kpt_valid(k, "left_shoulder", 0.20)
        fallback_x = pb[2] - 65.0

    if elb:
        cx, cy = elb
    elif sh:
        cx = sh[0] + (-45.0 if image_side == "left" else 45.0)
        cy = min(float(h - 45), max(380.0, sh[1] + 150.0))
    else:
        cx, cy = fallback_x, 425.0

    # Ensure box includes both the elbow bend and the table contact edge near the bottom
    x1 = cx - 60.0
    x2 = cx + 60.0
    y1 = min(cy - 55.0, float(h - 115))
    y2 = min(float(h - 1), max(cy + 58.0, float(h - 8)))
    return clamp_box(x1, y1, x2, y2, w, h, min_size=60.0)


def build_hand_on_face_box(feat: dict) -> list[float]:
    """Box tightly around the hand touching / propping up the face or chin."""
    w, h = feat["width"], feat["height"]
    k = feat.get("keypoints", {})
    pb = build_person_box(feat)

    nose = kpt_valid(k, "nose", 0.18)
    le = kpt_valid(k, "left_eye", 0.18)
    re = kpt_valid(k, "right_eye", 0.18)
    lw = kpt_valid(k, "left_wrist", 0.18)
    rw = kpt_valid(k, "right_wrist", 0.18)

    if nose:
        fx, fy = nose
    elif le and re:
        fx, fy = 0.5 * (le[0] + re[0]), 0.5 * (le[1] + re[1]) + 22.0
    else:
        fx, fy = 0.5 * (pb[0] + pb[2]), pb[1] + 95.0

    # Pick wrist closest to the face/chin if visible
    chin_y = fy + 38.0
    best_w = None
    best_d = 9999.0
    for wr in (lw, rw):
        if wr:
            d = math.hypot(wr[0] - fx, wr[1] - chin_y)
            if d < best_d:
                best_d = d
                best_w = wr

    if best_w and best_d < 175.0:
        x1 = min(fx - 35.0, best_w[0] - 42.0)
        x2 = max(fx + 35.0, best_w[0] + 42.0)
        y1 = min(fy - 30.0, best_w[1] - 42.0)
        y2 = max(chin_y + 28.0, best_w[1] + 42.0)
    else:
        x1, x2 = fx - 65.0, fx + 65.0
        y1, y2 = fy - 35.0, chin_y + 48.0

    return clamp_box(x1, y1, x2, y2, w, h, min_size=65.0)


def xyxy_to_yolo(box: list[float], w: int, h: int) -> str:
    x1, y1, x2, y2 = box
    xc = ((x1 + x2) / 2.0) / w
    yc = ((y1 + y2) / 2.0) / h
    bw = (x2 - x1) / w
    bh = (y2 - y1) / h
    return f"{xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}"


def draw_preview(img_path: Path, boxes: list[dict], score: float | None, status: str, out_path: Path) -> None:
    img = cv2.imread(str(img_path))
    if img is None:
        return
    for b in boxes:
        x1, y1, x2, y2 = [int(round(v)) for v in b["bbox"]]
        lbl = b["class"]
        color = CLASS_COLORS_BGR.get(lbl, (255, 255, 255))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        tag = lbl
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        ty = max(th + 6, y1 - 4)
        cv2.rectangle(img, (x1, ty - th - 4), (x1 + tw + 6, ty + 2), color, -1)
        cv2.putText(img, tag, (x1 + 3, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

    # Top-left status & score badge
    badge_bg = (30, 120, 30) if status.startswith("good") else ((80, 80, 80) if status == "no_person" else (30, 30, 170))
    score_txt = f"Score: {score:.2f}" if score is not None else "No Person"
    badge = f"{status} | {score_txt}"
    (bw, bh), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    cv2.rectangle(img, (8, 8), (18 + bw, 18 + bh + 6), badge_bg, -1)
    cv2.putText(img, badge, (13, 14 + bh), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])


def link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def assign_time_block_splits(total_frames: int, block_size: int = 40) -> dict[int, str]:
    """Assign 80/20 train/val split by contiguous time blocks to avoid frame leakage."""
    splits: dict[int, str] = {}
    for idx in range(1, total_frames + 1):
        block_id = (idx - 1) // block_size
        # Every 5th block goes to validation (block_id % 5 == 3 puts val inside post-2523 too!)
        splits[idx] = "val" if (block_id % 5 == 3) else "train"
    return splits


def build_qa_showcase(records: list[dict], preview_dir: Path, out_path: Path) -> None:
    """Create a 4x4 visual QA contact sheet covering all classes & edge cases."""
    buckets = {
        "good_posture_pre2523": [r for r in records if r["status"] == "good_posture" and r["index"] <= 2523],
        "good_posture_post2523": [r for r in records if r["status"] == "good_posture" and r["index"] > 2523],
        "good_drinking": [r for r in records if r["status"] == "good_drinking"],
        "slouch_only": [r for r in records if r["status"] == "bad" and r["slouching"] and not r["elbow_img_left"] and not r["elbow_img_right"] and not r["hand_on_face"]],
        "elbow_only": [r for r in records if r["status"] == "bad" and not r["slouching"] and (r["elbow_img_left"] or r["elbow_img_right"]) and not r["hand_on_face"]],
        "hand_on_face": [r for r in records if r["status"] == "bad" and r["hand_on_face"]],
        "multi_mistake": [r for r in records if r["status"] == "bad" and r["num_mistakes"] >= 3],
        "no_person": [r for r in records if r["status"] == "no_person"],
    }

    picks: list[dict] = []
    for key, items in buckets.items():
        if not items:
            continue
        step = max(1, len(items) // 2)
        for item in items[::step][:2]:
            picks.append(item)
    picks = picks[:16]

    cols, rows = 4, 4
    cw, ch = 320, 240
    canvas = np.full((rows * ch, cols * cw, 3), 20, dtype=np.uint8)
    for i, r in enumerate(picks):
        rr, cc = i // cols, i % cols
        im = cv2.imread(str(preview_dir / r["filename"]))
        if im is not None:
            canvas[rr * ch : (rr + 1) * ch, cc * cw : (cc + 1) * cw] = cv2.resize(im, (cw, ch))
    cv2.imwrite(str(out_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 90])


def main() -> int:
    manifest = json.loads(Path("data/audit_sheets/manifest.json").read_text(encoding="utf-8"))
    features_data = json.loads(Path("data/extracted_features.json").read_text(encoding="utf-8"))
    features_by_idx = {f["index"]: f for f in features_data["frames"]}
    total_frames = manifest["total_frames"]

    # 1. Load & validate all 10 shard JSONs
    merged_labels: dict[int, dict] = {}
    for shard in manifest["shards"]:
        shard_path = Path(shard["output_json"])
        if not shard_path.exists():
            raise FileNotFoundError(f"Missing shard output: {shard_path}")
        shard_map = expand_shard(shard_path, shard["start_index"], shard["end_index"])
        merged_labels.update(shard_map)

    assert len(merged_labels) == total_frames, f"Expected {total_frames}, got {len(merged_labels)}"
    print(f"Loaded and validated all {total_frames} frames across {len(manifest['shards'])} shards.")

    # 2. Prepare directories
    raw_dir = Path("data/raw")
    yolo_root = Path("data/yolo_dataset")
    preview_dir = Path("data/annotated_preview")
    for split in ("train", "val"):
        (yolo_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (yolo_root / "labels" / split).mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)

    splits = assign_time_block_splits(total_frames, block_size=40)

    # 3. Build multi-box YOLO annotations, scores, and previews
    records: list[dict] = []
    status_counts = Counter()
    box_counts = Counter()
    split_counts = Counter()
    scores_all: list[float] = []
    pre2523_good = 0

    for idx in range(1, total_frames + 1):
        feat = features_by_idx[idx]
        lbl = merged_labels[idx]
        status = lbl["status"]
        w, h = feat["width"], feat["height"]
        split = splits[idx]

        boxes: list[dict] = []
        if status == "no_person":
            pass
        elif status in ("good_posture", "good_drinking"):
            boxes.append({"class": status, "class_id": CLASS_TO_ID[status], "bbox": build_person_box(feat)})
            if idx <= 2523:
                pre2523_good += 1
        elif status == "bad":
            if lbl["slouching"]:
                boxes.append({"class": "bad_slouching", "class_id": CLASS_TO_ID["bad_slouching"], "bbox": build_slouch_box(feat)})
            if lbl["elbow_img_left"]:
                boxes.append({"class": "bad_elbow_on_table", "class_id": CLASS_TO_ID["bad_elbow_on_table"], "bbox": build_elbow_box(feat, "left")})
            if lbl["elbow_img_right"]:
                boxes.append({"class": "bad_elbow_on_table", "class_id": CLASS_TO_ID["bad_elbow_on_table"], "bbox": build_elbow_box(feat, "right")})
            if lbl["hand_on_face"]:
                boxes.append({"class": "bad_hand_on_face", "class_id": CLASS_TO_ID["bad_hand_on_face"], "bbox": build_hand_on_face_box(feat)})

        class_labels = [b["class"] for b in boxes]
        score = compute_posture_score(class_labels, person_present=(status != "no_person"))

        status_counts[status] += 1
        split_counts[split] += 1
        for b in boxes:
            box_counts[b["class"]] += 1
        if score is not None:
            scores_all.append(score)

        # Write YOLO image link/copy & label .txt
        src_img = raw_dir / feat["filename"]
        dst_img = yolo_root / "images" / split / feat["filename"]
        dst_lbl = yolo_root / "labels" / split / (src_img.stem + ".txt")
        link_or_copy(src_img, dst_img)

        yolo_lines = [f"{b['class_id']} {xyxy_to_yolo(b['bbox'], w, h)}" for b in boxes]
        dst_lbl.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")

        # Draw preview image
        draw_preview(src_img, boxes, score, status, preview_dir / feat["filename"])

        num_mistakes = sum(1 for b in boxes if b["class"].startswith("bad_"))
        records.append(
            {
                "index": idx,
                "filename": feat["filename"],
                "split": split,
                "status": status,
                "score": score,
                "num_mistakes": num_mistakes,
                "slouching": lbl["slouching"],
                "elbow_img_left": lbl["elbow_img_left"],
                "elbow_img_right": lbl["elbow_img_right"],
                "hand_on_face": lbl["hand_on_face"],
                "brightness": feat["brightness"],
                "boxes": boxes,
            }
        )

    # 4. Write classes.txt and data.yaml
    (yolo_root / "classes.txt").write_text("\n".join(CLASS_NAMES) + "\n", encoding="utf-8")
    yaml_lines = [
        f"path: {yolo_root.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        f"nc: {len(CLASS_NAMES)}",
        "names:",
    ] + [f"  {i}: {name}" for i, name in enumerate(CLASS_NAMES)]
    (yolo_root / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    # 5. Write master CSV & JSON
    csv_path = Path("data/annotations.csv")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "index",
                "filename",
                "split",
                "status",
                "score",
                "num_mistakes",
                "slouching",
                "elbow_img_left",
                "elbow_img_right",
                "hand_on_face",
                "brightness",
                "num_boxes",
                "classes",
            ]
        )
        for r in records:
            writer.writerow(
                [
                    r["index"],
                    r["filename"],
                    r["split"],
                    r["status"],
                    "" if r["score"] is None else f"{r['score']:.3f}",
                    r["num_mistakes"],
                    int(r["slouching"]),
                    int(r["elbow_img_left"]),
                    int(r["elbow_img_right"]),
                    int(r["hand_on_face"]),
                    r["brightness"],
                    len(r["boxes"]),
                    "|".join(b["class"] for b in r["boxes"]),
                ]
            )

    summary = {
        "total_frames": total_frames,
        "splits": dict(split_counts),
        "status_counts": dict(status_counts),
        "good_found_before_2524": pre2523_good,
        "box_counts": dict(box_counts),
        "mean_posture_score": round(float(np.mean(scores_all)), 4) if scores_all else None,
    }
    Path("data/annotations.json").write_text(
        json.dumps({"summary": summary, "frames": records}, indent=2),
        encoding="utf-8",
    )

    # 6. Build visual QA showcase sheet
    build_qa_showcase(records, preview_dir, Path("data/qa_showcase.jpg"))

    print("\n=== DATASET BUILD COMPLETE ===")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
