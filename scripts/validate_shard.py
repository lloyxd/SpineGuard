"""Validate a subagent's audit shard JSON covers every frame cleanly with valid labels.

Usage:
    python scripts/validate_shard.py data/audit_results/shard_01.json 1 273
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

VALID_STATUSES = {"no_person", "good_posture", "good_drinking", "bad"}


def expand_shard(path: Path, expected_start: int, expected_end: int) -> dict[int, dict]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    entries = raw.get("segments") or raw.get("frames") or []
    if not isinstance(entries, list) or not entries:
        raise ValueError("JSON must contain a non-empty 'segments' (or 'frames') list.")

    covered: dict[int, dict] = {}
    for i, item in enumerate(entries):
        status = item.get("status")
        if status not in VALID_STATUSES:
            raise ValueError(f"Entry {i}: invalid status {status!r}; expected one of {VALID_STATUSES}")

        slouching = bool(item.get("slouching", False))
        elbow_l = bool(item.get("elbow_img_left", False))
        elbow_r = bool(item.get("elbow_img_right", False))
        hand_face = bool(item.get("hand_on_face", False))

        if status == "bad" and not (slouching or elbow_l or elbow_r or hand_face):
            raise ValueError(f"Entry {i}: status='bad' requires at least one mistake flag set to true.")
        if status != "bad" and (slouching or elbow_l or elbow_r or hand_face):
            raise ValueError(f"Entry {i}: status={status!r} must have all mistake flags false.")

        if "range" in item:
            a, b = int(item["range"][0]), int(item["range"][1])
            if a > b:
                raise ValueError(f"Entry {i}: invalid range [{a}, {b}]")
            indices = range(a, b + 1)
        elif "index" in item:
            idx = int(item["index"])
            indices = [idx]
        else:
            raise ValueError(f"Entry {i}: must have 'range': [start, end] or 'index': int")

        rec = {
            "status": status,
            "slouching": slouching,
            "elbow_img_left": elbow_l,
            "elbow_img_right": elbow_r,
            "hand_on_face": hand_face,
        }
        for idx in indices:
            if idx < expected_start or idx > expected_end:
                raise ValueError(f"Frame #{idx} is outside shard range [{expected_start}, {expected_end}]")
            if idx in covered:
                raise ValueError(f"Duplicate annotation for frame #{idx}")
            covered[idx] = rec

    missing = [idx for idx in range(expected_start, expected_end + 1) if idx not in covered]
    if missing:
        preview = missing[:15]
        raise ValueError(f"Missing {len(missing)} frames (first few: {preview})")

    return covered


def main() -> int:
    if len(sys.argv) != 4:
        print("Usage: python scripts/validate_shard.py <shard.json> <start_idx> <end_idx>")
        return 2
    path = Path(sys.argv[1])
    start_idx = int(sys.argv[2])
    end_idx = int(sys.argv[3])
    covered = expand_shard(path, start_idx, end_idx)

    counts: dict[str, int] = {}
    mistakes = {"slouching": 0, "elbow_img_left": 0, "elbow_img_right": 0, "hand_on_face": 0}
    for rec in covered.values():
        counts[rec["status"]] = counts.get(rec["status"], 0) + 1
        for k in mistakes:
            if rec[k]:
                mistakes[k] += 1

    print(f"VALID: {path} covers all {len(covered)} frames (#{start_idx}..#{end_idx})")
    print(f"  Statuses: {counts}")
    print(f"  Mistakes: {mistakes}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
