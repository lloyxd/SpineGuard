"""Generate 10 disjoint shards of high-clarity 4x4 contact sheets covering all 2,723 frames.

Each cell shows the raw 320x240 image plus a crisp top label strip with the 1-based
frame number and lightweight pose cues (brightness, detected objects, draft estimate)
so visual audit subagents can verify every frame accurately.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np


NUM_SHARDS = 10
COLS = 5
ROWS = 5
CELL_W = 224
CELL_H = 168
HEADER_H = 22
PER_SHEET = COLS * ROWS


def compute_draft_hint(frame: dict, baseline: dict) -> str:
    """Short non-binding heuristic hint shown in the contact-sheet header strip."""
    if frame["person_conf"] < 0.35 and frame["det_person_conf"] < 0.35:
        return "NO_PERSON?"

    k = frame.get("keypoints", {})
    tags: list[str] = []

    nose = k.get("nose")
    ls = k.get("left_shoulder")
    rs = k.get("right_shoulder")
    le = k.get("left_elbow")   # image-right
    re = k.get("right_elbow")  # image-left
    lw = k.get("left_wrist")
    rw = k.get("right_wrist")

    # Drinking check (bottle or cup)
    objs = {o["class"] for o in frame.get("objects", [])}
    if "bottle" in objs or "cup" in objs or "wine_glass" in objs:
        tags.append("DRINK?")

    # Slouch check vs baseline
    if nose and ls and rs and nose[2] > 0.3 and ls[2] > 0.3 and rs[2] > 0.3:
        sh_y = 0.5 * (ls[1] + rs[1])
        tilt = abs(ls[1] - rs[1])
        neck_dy = sh_y - nose[1]
        if (
            nose[1] > baseline["nose_y"] + 24
            or sh_y > baseline["sh_y"] + 18
            or tilt > 18
            or neck_dy < baseline["neck_dy"] - 25
        ):
            tags.append("SLOUCH?")

    # Elbow near desk edge (image-left = right_elbow, image-right = left_elbow)
    if re and re[2] > 0.3 and re[1] > 405:
        tags.append("ELB_L?")
    if le and le[2] > 0.3 and le[1] > 410:
        tags.append("ELB_R?")

    # Hand near face
    if nose and nose[2] > 0.3:
        for w in (lw, rw):
            if w and w[2] > 0.3:
                dist = math.hypot(w[0] - nose[0], w[1] - nose[1])
                if dist < 115 and "DRINK?" not in tags:
                    tags.append("FACE?")
                    break

    if not tags:
        tags.append("GOOD?")
    return " ".join(tags)


def render_sheet(frames_chunk: list[dict], raw_dir: Path, out_path: Path, baseline: dict) -> None:
    grid_w = COLS * CELL_W
    grid_h = ROWS * (CELL_H + HEADER_H)
    canvas = np.full((grid_h, grid_w, 3), 24, dtype=np.uint8)

    for i, f in enumerate(frames_chunk):
        r = i // COLS
        c = i % COLS
        x0 = c * CELL_W
        y0 = r * (CELL_H + HEADER_H)

        img = cv2.imread(str(raw_dir / f["filename"]))
        if img is not None:
            thumb = cv2.resize(img, (CELL_W, CELL_H), interpolation=cv2.INTER_AREA)
            canvas[y0 + HEADER_H : y0 + HEADER_H + CELL_H, x0 : x0 + CELL_W] = thumb

        hint = compute_draft_hint(f, baseline)
        header_bg = (35, 85, 35) if hint == "GOOD?" else ((70, 70, 70) if "NO_PERSON" in hint else (45, 45, 95))
        cv2.rectangle(canvas, (x0, y0), (x0 + CELL_W - 1, y0 + HEADER_H - 1), header_bg, -1)
        label = f"#{f['index']:04d} | {hint}"
        cv2.putText(
            canvas,
            label,
            (x0 + 4, y0 + 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.rectangle(canvas, (x0, y0), (x0 + CELL_W - 1, y0 + HEADER_H + CELL_H - 1), (90, 90, 90), 1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 72])


def main() -> int:
    feat_path = Path("data/extracted_features.json")
    raw_dir = Path("data/raw")
    out_root = Path("data/audit_sheets")
    out_root.mkdir(parents=True, exist_ok=True)

    data = json.loads(feat_path.read_text(encoding="utf-8"))
    frames = data["frames"]
    n = len(frames)

    # Calibrate baseline from #2524..#2723
    ideal = frames[2523:]
    nose_ys = [f["keypoints"]["nose"][1] for f in ideal if "nose" in f["keypoints"] and f["keypoints"]["nose"][2] > 0.4]
    sh_ys = [
        0.5 * (f["keypoints"]["left_shoulder"][1] + f["keypoints"]["right_shoulder"][1])
        for f in ideal
        if "left_shoulder" in f["keypoints"] and "right_shoulder" in f["keypoints"]
    ]
    neck_dys = [
        0.5 * (f["keypoints"]["left_shoulder"][1] + f["keypoints"]["right_shoulder"][1]) - f["keypoints"]["nose"][1]
        for f in ideal
        if "nose" in f["keypoints"] and "left_shoulder" in f["keypoints"] and "right_shoulder" in f["keypoints"]
    ]
    baseline = {
        "nose_y": round(float(np.median(nose_ys)), 2),
        "sh_y": round(float(np.median(sh_ys)), 2),
        "neck_dy": round(float(np.median(neck_dys)), 2),
    }

    shard_size = math.ceil(n / NUM_SHARDS)
    manifest = {"total_frames": n, "baseline": baseline, "shards": []}

    for s in range(NUM_SHARDS):
        start_i = s * shard_size
        end_i = min(n, (s + 1) * shard_size)
        shard_frames = frames[start_i:end_i]
        shard_id = f"shard_{s + 1:02d}"
        shard_dir = out_root / shard_id
        shard_dir.mkdir(parents=True, exist_ok=True)

        sheets: list[dict] = []
        for k in range(0, len(shard_frames), PER_SHEET):
            chunk = shard_frames[k : k + PER_SHEET]
            f_start = chunk[0]["index"]
            f_end = chunk[-1]["index"]
            sheet_name = f"sheet_{k // PER_SHEET + 1:02d}_{f_start:04d}_{f_end:04d}.jpg"
            sheet_path = shard_dir / sheet_name
            render_sheet(chunk, raw_dir, sheet_path, baseline)
            sheets.append(
                {
                    "path": str(sheet_path).replace("\\", "/"),
                    "start_index": f_start,
                    "end_index": f_end,
                    "count": len(chunk),
                }
            )

        manifest["shards"].append(
            {
                "shard_id": shard_id,
                "start_index": shard_frames[0]["index"],
                "end_index": shard_frames[-1]["index"],
                "frame_count": len(shard_frames),
                "sheet_count": len(sheets),
                "sheets": sheets,
                "output_json": f"data/audit_results/{shard_id}.json",
            }
        )
        print(
            f"{shard_id}: frames #{shard_frames[0]['index']}..#{shard_frames[-1]['index']} "
            f"({len(shard_frames)} frames, {len(sheets)} sheets)"
        )

    Path("data/audit_results").mkdir(parents=True, exist_ok=True)
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote manifest to {out_root / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
