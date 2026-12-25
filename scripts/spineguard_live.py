"""Live SpineGuard posture monitor with rolling average score and alerts.

Starts each frame at 1.00 and deducts per detected mistake bounding box.
Maintains a rolling average over a configurable time window and sends a
Windows notification + optional chime when posture stays below threshold.

Usage:
    python scripts/spineguard_live.py --weights runs/spineguard/yolo11s_posture/weights/best.pt
"""

from __future__ import annotations

import argparse
import sys
import time
import winsound
from collections import Counter, deque
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_config import (
    CLASS_COLORS_BGR,
    GOOD_CLASSES,
    MISTAKE_CLASSES,
    compute_posture_score,
)


def send_alert(title: str, message: str, sound: bool = True) -> None:
    if sound:
        try:
            winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)
        except Exception:
            pass
    try:
        from plyer import notification

        notification.notify(
            title=title,
            message=message,
            app_name="SpineGuard",
            timeout=5,
        )
    except Exception:
        print(f"\n[ALERT] {title}: {message}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Live SpineGuard posture monitor.")
    parser.add_argument(
        "--weights",
        type=Path,
        default=Path("models/spineguard_yolo11s_best.pt"),
    )
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--window-sec", type=float, default=8.0, help="Rolling average window in seconds")
    parser.add_argument("--alert-threshold", type=float, default=0.85, help="Alert if rolling score drops below this")
    parser.add_argument("--cooldown-sec", type=float, default=30.0, help="Minimum seconds between alerts")
    parser.add_argument("--no-sound", action="store_true")
    parser.add_argument("--no-preview", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.weights.exists():
        raise FileNotFoundError(f"Model weights not found: {args.weights}")

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(str(args.weights))

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera {args.camera}")

    history: deque[tuple[float, float, list[str]]] = deque()
    last_alert_time = 0.0
    print(f"SpineGuard live running on device={device}. Press 'q' to quit.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.05)
                continue

            res = model.predict(frame, imgsz=640, conf=args.conf, device=device, verbose=False)[0]
            now = time.monotonic()

            detected_labels: list[str] = []
            draw_items: list[tuple[str, float, tuple[int, int, int, int]]] = []
            if res.boxes is not None and len(res.boxes) > 0:
                for b, c, cl in zip(
                    res.boxes.xyxy.cpu().numpy(),
                    res.boxes.conf.cpu().numpy(),
                    res.boxes.cls.cpu().numpy().astype(int),
                ):
                    lbl = res.names[int(cl)]
                    detected_labels.append(lbl)
                    draw_items.append((lbl, float(c), tuple(int(v) for v in b)))

            mistakes = [lbl for lbl in detected_labels if lbl in MISTAKE_CLASSES]
            has_good = any(lbl in GOOD_CLASSES for lbl in detected_labels)
            person_present = bool(mistakes or has_good)

            score = compute_posture_score(mistakes, person_present=person_present)
            if score is not None:
                history.append((now, score, mistakes))

            while history and (now - history[0][0]) > args.window_sec:
                history.popleft()

            rolling_avg = (
                sum(s for _, s, _ in history) / len(history) if history else None
            )

            # Trigger alert if we have at least half a window of samples and avg < threshold
            if (
                rolling_avg is not None
                and len(history) >= 5
                and (now - history[0][0]) >= args.window_sec * 0.6
                and rolling_avg < args.alert_threshold
                and (now - last_alert_time) >= args.cooldown_sec
            ):
                counts = Counter(m for _, _, ms in history for m in ms)
                top_issues = ", ".join(
                    k.replace("bad_", "").replace("_", " ")
                    for k, _ in counts.most_common(3)
                )
                send_alert(
                    "SpineGuard: Fix Your Posture!",
                    f"Score {rolling_avg:.2f} — Detected: {top_issues or 'bad posture'}",
                    sound=not args.no_sound,
                )
                last_alert_time = now

            if not args.no_preview:
                vis = frame.copy()
                # If mistakes are present, draw only mistake boxes; otherwise draw single best green good box
                if mistakes:
                    items_to_draw = [item for item in draw_items if item[0] in MISTAKE_CLASSES]
                else:
                    good_items = [item for item in draw_items if item[0] in GOOD_CLASSES]
                    items_to_draw = [max(good_items, key=lambda x: x[1])] if good_items else []

                for lbl, conf, (x1, y1, x2, y2) in items_to_draw:
                    color = CLASS_COLORS_BGR.get(lbl, (255, 255, 255))
                    cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(
                        vis,
                        f"{lbl} {conf:.2f}",
                        (x1 + 4, max(22, y1 + 22)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        color,
                        2,
                        cv2.LINE_AA,
                    )

                h_frame = vis.shape[0]
                cv2.rectangle(vis, (10, h_frame - 74), (305, h_frame - 10), (0, 0, 0), -1)
                frame_str = f"{score:.2f}" if score is not None else "No person"
                avg_str = f"{rolling_avg:.2f}" if rolling_avg is not None else "--"
                bar_color = (50, 205, 50) if (rolling_avg or 1.0) >= args.alert_threshold else (40, 40, 240)
                cv2.putText(vis, f"Frame Score: {frame_str}", (20, h_frame - 48), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2)
                cv2.putText(vis, f"Rolling Avg: {avg_str}", (20, h_frame - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, bar_color, 2)
                cv2.imshow("SpineGuard Live", vis)
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), ord("Q"), 27):
                    break
            else:
                time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if not args.no_preview:
            cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
