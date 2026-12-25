"""Hotkey-driven contrastive capture tool for hard posture cases (elbows on vs off table).

Saves raw frames into data/hard_cases/<mode>/ so they can be auto-boxed with
YOLO11m-Pose and mixed directly into the YOLO training dataset for fine-tuning.

Controls (in the preview window):
    [G] Good posture (upright, BOTH elbows OFF/behind table - typing, mouse, etc.)
    [B] Bad: BOTH elbows resting ON table (upright torso)
    [L] Bad: Photo-LEFT elbow resting ON table only
    [R] Bad: Photo-RIGHT elbow resting ON table only
    [D] Good drinking (upright with water bottle or cup - optional)
    [SPACE] Pause / Idle (safe while changing posture)
    [Q / ESC] Quit

Usage:
    python scripts/capture_hard_cases.py
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2


MODES = {
    "good_posture": ("G", "GOOD (elbows OFF table)", (50, 205, 50), 80),
    "both_elbows": ("B", "BAD: BOTH elbows ON table", (40, 40, 240), 60),
    "left_elbow": ("L", "BAD: Photo-LEFT elbow ON table", (40, 80, 240), 35),
    "right_elbow": ("R", "BAD: Photo-RIGHT elbow ON table", (40, 80, 240), 35),
    "good_drinking": ("D", "GOOD: Drinking (optional)", (80, 220, 140), 30),
}

KEY_TO_MODE = {
    ord("g"): "good_posture",
    ord("G"): "good_posture",
    ord("b"): "both_elbows",
    ord("B"): "both_elbows",
    ord("l"): "left_elbow",
    ord("L"): "left_elbow",
    ord("r"): "right_elbow",
    ord("R"): "right_elbow",
    ord("d"): "good_drinking",
    ord("D"): "good_drinking",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Capture contrastive hard-case posture images.")
    parser.add_argument("--output", type=Path, default=Path("data/hard_cases"))
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--interval", type=float, default=0.4, help="Seconds between saved frames while active")
    parser.add_argument("--jpeg-quality", type=int, default=90)
    return parser.parse_args()


def open_camera(index: int) -> cv2.VideoCapture:
    backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if sys.platform == "win32" else [cv2.CAP_ANY]
    for backend in backends:
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            ok = False
            for _ in range(5):
                ok, _ = cap.read()
                if ok:
                    time.sleep(0.04)
            if ok:
                return cap
        cap.release()
    raise RuntimeError(f"Could not open webcam {index}")


def count_existing(root: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    for mode in MODES:
        d = root / mode
        d.mkdir(parents=True, exist_ok=True)
        counts[mode] = len(list(d.glob("*.jpg")))
    return counts


def draw_hud(frame, active_mode: str | None, counts: dict[str, int]):
    vis = frame.copy()
    h, w = vis.shape[:2]

    # Top status banner
    if active_mode is None:
        banner_color = (60, 60, 60)
        banner_text = "IDLE (press G / B / L / R / D to record, SPACE to pause)"
    else:
        _, desc, banner_color, _ = MODES[active_mode]
        banner_text = f"RECORDING -> {desc}   [SPACE to pause]"

    cv2.rectangle(vis, (0, 0), (w, 34), banner_color, -1)
    cv2.putText(vis, banner_text, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

    # Bottom counts bar
    cv2.rectangle(vis, (0, h - 54), (w, h), (20, 20, 20), -1)
    line1 = (
        f"[G] Good:{counts['good_posture']}/80  "
        f"[B] BothElb:{counts['both_elbows']}/60  "
        f"[L] LeftElb:{counts['left_elbow']}/35"
    )
    line2 = (
        f"[R] RightElb:{counts['right_elbow']}/35  "
        f"[D] Drink:{counts['good_drinking']}/30  "
        f"[SPACE] Pause  [Q] Quit"
    )
    cv2.putText(vis, line1, (10, h - 32), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.putText(vis, line2, (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 1, cv2.LINE_AA)
    return vis


def main() -> int:
    args = parse_args()
    counts = count_existing(args.output)
    cap = open_camera(args.camera)

    active_mode: str | None = None
    last_save = 0.0
    session_saved = 0

    print("SpineGuard Hard-Case Capture started (starts IDLE).")
    print("Keys: [G]=Good (elbows OFF) | [B]=Both elbows ON | [L]=Left elbow ON | [R]=Right elbow ON | [D]=Drinking | [SPACE]=Pause | [Q]=Quit")

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.03)
                continue

            now = time.monotonic()
            if active_mode is not None and (now - last_save) >= args.interval:
                ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                out_path = args.output / active_mode / f"hc_{active_mode}_{ts}.jpg"
                ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), args.jpeg_quality])
                if ok_enc:
                    out_path.write_bytes(buf.tobytes())
                    counts[active_mode] += 1
                    session_saved += 1
                    last_save = now
                    print(
                        f"\rSaved {session_saved} this session | "
                        + " ".join(f"{k}:{v}" for k, v in counts.items()),
                        end="",
                        flush=True,
                    )

            vis = draw_hud(frame, active_mode, counts)
            cv2.imshow("SpineGuard - Hard-Case Capture", vis)
            key = cv2.waitKey(25) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                print("\nDone capturing hard cases.")
                break
            elif key == ord(" "):
                active_mode = None
                print("\nPaused (IDLE).")
            elif key in KEY_TO_MODE:
                active_mode = KEY_TO_MODE[key]
                last_save = now + 0.35  # brief 0.35s grace delay after pressing key
                print(f"\nRecording mode -> {active_mode}")
    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        cap.release()
        cv2.destroyAllWindows()

    print("\nFinal hard-case counts:", counts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
