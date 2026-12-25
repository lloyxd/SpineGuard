"""Group 2,723 frames into pose-consistent temporal segments and render ultra-lightweight
(<=42 KB) 3x3 keyframe contact sheets split into 8 shards for fast Grok 4.7 High auditing.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np


NUM_SHARDS = 8
COLS = 3
ROWS = 3
CELL_W = 220
CELL_H = 165
HEADER_H = 18
PER_SHEET = COLS * ROWS


def pose_summary(f: dict) -> dict | None:
    if f["person_conf"] < 0.35 and f["det_person_conf"] < 0.35:
        return None
    k = f.get("keypoints", {})
    pts = {}
    for name in (
        "nose",
        "left_shoulder",
        "right_shoulder",
        "left_elbow",
        "right_elbow",
        "left_wrist",
        "right_wrist",
    ):
        v = k.get(name)
        if v and v[2] > 0.25:
            pts[name] = (float(v[0]), float(v[1]))

    # Hand-near-face indicator so lifting/lowering hand to face always splits segment
    near_face = False
    if "nose" in pts:
        nx, ny = pts["nose"]
        for wn in ("left_wrist", "right_wrist"):
            if wn in pts and math.hypot(pts[wn][0] - nx, pts[wn][1] - ny) < 130.0:
                near_face = True
                break

    objs = tuple(
        sorted({o["class"] for o in f.get("objects", []) if o["class"] in ("bottle", "cup", "wine_glass")})
    )
    return {"pts": pts, "near_face": near_face, "objs": objs}


def same_segment(anchor: dict | None, curr: dict | None) -> bool:
    if (anchor is None) != (curr is None):
        return False
    if anchor is None and curr is None:
        return True
    if anchor["objs"] != curr["objs"]:
        return False
    if anchor["near_face"] != curr["near_face"]:
        return False

    p1, p2 = anchor["pts"], curr["pts"]
    for name, max_d in (
        ("nose", 22.0),
        ("left_shoulder", 20.0),
        ("right_shoulder", 20.0),
        ("left_elbow", 24.0),
        ("right_elbow", 24.0),
        ("left_wrist", 48.0),
        ("right_wrist", 48.0),
    ):
        if (name in p1) != (name in p2):
            return False
        if name in p1:
            if math.hypot(p1[name][0] - p2[name][0], p1[name][1] - p2[name][1]) > max_d:
                return False
    return True


def save_compact_jpeg(img: np.ndarray, out_path: Path, max_kb: float = 42.0) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for q in (66, 58, 50, 42, 35):
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok and len(buf) <= max_kb * 1024:
            out_path.write_bytes(buf.tobytes())
            return len(buf)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 32])
    out_path.write_bytes(buf.tobytes())
    return len(buf)


def render_segment_sheet(
    seg_chunk: list[dict], raw_dir: Path, out_path: Path
) -> int:
    grid_w = COLS * CELL_W
    grid_h = ROWS * (CELL_H + HEADER_H)
    canvas = np.full((grid_h, grid_w, 3), 24, dtype=np.uint8)

    for i, seg in enumerate(seg_chunk):
        r, c = i // COLS, i % COLS
        x0 = c * CELL_W
        y0 = r * (CELL_H + HEADER_H)

        img = cv2.imread(str(raw_dir / seg["rep_filename"]))
        if img is not None:
            thumb = cv2.resize(img, (CELL_W, CELL_H), interpolation=cv2.INTER_AREA)
            canvas[y0 + HEADER_H : y0 + HEADER_H + CELL_H, x0 : x0 + CELL_W] = thumb

        cv2.rectangle(canvas, (x0, y0), (x0 + CELL_W - 1, y0 + HEADER_H - 1), (40, 40, 40), -1)
        if seg["start_index"] == seg["end_index"]:
            lbl = f"S{seg['seg_id']:03d} #{seg['start_index']}"
        else:
            lbl = f"S{seg['seg_id']:03d} #{seg['start_index']}-#{seg['end_index']} ({seg['count']}f)"
        cv2.putText(
            canvas,
            lbl,
            (x0 + 4, y0 + 13),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.39,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.rectangle(canvas, (x0, y0), (x0 + CELL_W - 1, y0 + HEADER_H + CELL_H - 1), (95, 95, 95), 1)

    return save_compact_jpeg(canvas, out_path, max_kb=42.0)


def main() -> int:
    data = json.loads(Path("data/extracted_features.json").read_text(encoding="utf-8"))
    frames = data["frames"]
    raw_dir = Path("data/raw")
    out_root = Path("data/audit_sheets")

    # Clean old shard folders
    for old in out_root.glob("shard_*"):
        if old.is_dir():
            for p in old.glob("*"):
                p.unlink()
            old.rmdir()

    # Build pose-consistent segments (cap non-empty segment length at 35 frames, empty at 150)
    raw_segs: list[list[dict]] = []
    cur: list[dict] = [frames[0]]
    cur_anchor = pose_summary(frames[0])

    for f in frames[1:]:
        ps = pose_summary(f)
        max_len = 150 if cur_anchor is None else 35
        if len(cur) < max_len and same_segment(cur_anchor, ps):
            cur.append(f)
        else:
            raw_segs.append(cur)
            cur = [f]
            cur_anchor = ps
    raw_segs.append(cur)

    segments: list[dict] = []
    for seg_id, grp in enumerate(raw_segs, start=1):
        mid = grp[len(grp) // 2]
        segments.append(
            {
                "seg_id": seg_id,
                "start_index": grp[0]["index"],
                "end_index": grp[-1]["index"],
                "count": len(grp),
                "rep_index": mid["index"],
                "rep_filename": mid["filename"],
            }
        )

    print(f"Built {len(segments)} pose-consistent segments covering {len(frames)} frames.")

    segs_per_shard = math.ceil(len(segments) / NUM_SHARDS)
    manifest = {
        "total_frames": len(frames),
        "total_segments": len(segments),
        "shards": [],
    }

    max_kb_seen = 0.0
    for s in range(NUM_SHARDS):
        s_segs = segments[s * segs_per_shard : (s + 1) * segs_per_shard]
        if not s_segs:
            continue
        shard_id = f"shard_{s + 1:02d}"
        shard_dir = out_root / shard_id
        shard_dir.mkdir(parents=True, exist_ok=True)

        sheets: list[dict] = []
        for k in range(0, len(s_segs), PER_SHEET):
            chunk = s_segs[k : k + PER_SHEET]
            sheet_name = (
                f"sheet_{k // PER_SHEET + 1:02d}_"
                f"S{chunk[0]['seg_id']:03d}_S{chunk[-1]['seg_id']:03d}.jpg"
            )
            sheet_path = shard_dir / sheet_name
            size_b = render_segment_sheet(chunk, raw_dir, sheet_path)
            max_kb_seen = max(max_kb_seen, size_b / 1024.0)
            sheets.append(
                {
                    "path": str(sheet_path).replace("\\", "/"),
                    "seg_start": chunk[0]["seg_id"],
                    "seg_end": chunk[-1]["seg_id"],
                    "frame_start": chunk[0]["start_index"],
                    "frame_end": chunk[-1]["end_index"],
                }
            )

        manifest["shards"].append(
            {
                "shard_id": shard_id,
                "start_index": s_segs[0]["start_index"],
                "end_index": s_segs[-1]["end_index"],
                "frame_count": s_segs[-1]["end_index"] - s_segs[0]["start_index"] + 1,
                "seg_start": s_segs[0]["seg_id"],
                "seg_end": s_segs[-1]["seg_id"],
                "segment_count": len(s_segs),
                "sheet_count": len(sheets),
                "sheets": sheets,
                "output_json": f"data/audit_results/{shard_id}.json",
            }
        )
        print(
            f"{shard_id}: frames #{s_segs[0]['start_index']}..#{s_segs[-1]['end_index']} "
            f"({len(s_segs)} segs, {len(sheets)} sheets)"
        )

    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Max sheet size: {max_kb_seen:.1f} KB. Saved manifest.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
