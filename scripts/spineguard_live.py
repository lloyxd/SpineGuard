"""Lightweight live SpineGuard posture monitor with rolling average score and alerts.

Efficiency features:
- Defaults to pure ONNXRuntime (models/spineguard_yolo11s_lite.onnx) with ZERO PyTorch
  imports at runtime (~4.5x less RAM, ~9x faster startup, keeps laptop dGPU asleep).
- Throttled inference cadence (default --fps 2.0 instead of 30 FPS -> ~15x less compute).
- Static-frame motion skip (reuses last detection when you haven't moved, refreshing at
  least every --max-skip-sec seconds).
- Falls back cleanly to PyTorch (.pt) if a .pt checkpoint is passed via --weights.

Usage:
    python scripts/spineguard_live.py
    python scripts/spineguard_live.py --no-preview --fps 1.5
    python scripts/spineguard_live.py --weights models/spineguard_yolo11s_best.pt
"""

from __future__ import annotations

import argparse
import sys
import time
import winsound
from collections import Counter, deque
from pathlib import Path

import cv2
import numpy as np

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


def default_weights_path() -> Path:
    lite = Path("models/spineguard_yolo11s_lite.onnx")
    if lite.exists():
        return lite
    return Path("models/spineguard_yolo11s_best.pt")


def load_detector(weights: Path, threads: int):
    """Return (predict_fn, backend_label) without importing PyTorch for ONNX weights."""
    if weights.suffix.lower() == ".onnx":
        from onnx_detector import OnnxYoloDetector

        det = OnnxYoloDetector(weights, threads=threads)

        def predict_onnx(frame: np.ndarray, conf: float):
            return det.predict(frame, conf=conf)

        return predict_onnx, f"ONNX CPU ({threads}t, {det.input_h}x{det.input_w})"

    # Lazy-load PyTorch/Ultralytics only when running a .pt checkpoint
    import torch
    from ultralytics import YOLO

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(str(weights))

    def predict_pt(frame: np.ndarray, conf: float):
        res = model.predict(frame, imgsz=640, conf=conf, device=device, verbose=False)[0]
        items: list[tuple[str, float, tuple[int, int, int, int]]] = []
        if res.boxes is not None and len(res.boxes) > 0:
            for b, c, cl in zip(
                res.boxes.xyxy.cpu().numpy(),
                res.boxes.conf.cpu().numpy(),
                res.boxes.cls.cpu().numpy().astype(int),
            ):
                items.append((res.names[int(cl)], float(c), tuple(int(v) for v in b)))
        return items

    return predict_pt, f"PyTorch ({'GPU' if device == 0 else 'CPU'})"


def frame_thumbnail(frame: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (64, 48), interpolation=cv2.INTER_AREA).astype(np.float32)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Lightweight live SpineGuard posture monitor.")
    parser.add_argument(
        "--weights",
        type=Path,
        default=default_weights_path(),
        help="Path to .onnx (recommended, lightweight) or .pt weights",
    )
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--fps", type=float, default=2.0, help="Inference checks per second (default: 2.0)")
    parser.add_argument("--threads", type=int, default=4, help="Max CPU threads for ONNXRuntime (default: 4)")
    parser.add_argument(
        "--motion-threshold",
        type=float,
        default=1.5,
        help="Skip neural net when frame diff < threshold; 0 disables skip (default: 1.5)",
    )
    parser.add_argument(
        "--max-skip-sec",
        type=float,
        default=2.0,
        help="Force a fresh model inference at least every N seconds even when still (default: 2.0)",
    )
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

    predict_fn, backend_label = load_detector(args.weights, threads=args.threads)

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera {args.camera}")
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    interval = 1.0 / max(0.2, args.fps)
    history: deque[tuple[float, float, list[str]]] = deque()
    last_tick = 0.0
    last_infer_time = 0.0
    last_alert_time = 0.0
    last_thumb: np.ndarray | None = None

    draw_items: list[tuple[str, float, tuple[int, int, int, int]]] = []
    mistakes: list[str] = []
    score: float | None = None
    rolling_avg: float | None = None
    skipped_last = False

    print(
        f"SpineGuard Live | {backend_label} | {args.fps:.1f} FPS | "
        f"motion-skip={args.motion_threshold} | Press 'q' to quit."
    )

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.05)
                continue

            now = time.monotonic()
            if (now - last_tick) >= interval:
                last_tick = now
                thumb = frame_thumbnail(frame)
                diff = 999.0 if last_thumb is None else float(np.mean(np.abs(thumb - last_thumb)))
                must_refresh = (now - last_infer_time) >= args.max_skip_sec

                if args.motion_threshold > 0 and diff < args.motion_threshold and not must_refresh:
                    skipped_last = True
                else:
                    draw_items = predict_fn(frame, args.conf)
                    detected_labels = [lbl for lbl, _, _ in draw_items]
                    mistakes = [lbl for lbl in detected_labels if lbl in MISTAKE_CLASSES]
                    has_good = any(lbl in GOOD_CLASSES for lbl in detected_labels)
                    score = compute_posture_score(mistakes, person_present=bool(mistakes or has_good))
                    last_thumb = thumb
                    last_infer_time = now
                    skipped_last = False

                if score is not None:
                    history.append((now, score, mistakes))

                while history and (now - history[0][0]) > args.window_sec:
                    history.popleft()

                rolling_avg = (
                    sum(s for _, s, _ in history) / len(history) if history else None
                )

                # Trigger alert if we have enough samples and rolling avg < threshold
                if (
                    rolling_avg is not None
                    and len(history) >= 3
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
                cv2.rectangle(vis, (10, h_frame - 92), (330, h_frame - 10), (0, 0, 0), -1)
                frame_str = f"{score:.2f}" if score is not None else "No person"
                avg_str = f"{rolling_avg:.2f}" if rolling_avg is not None else "--"
                bar_color = (50, 205, 50) if (rolling_avg or 1.0) >= args.alert_threshold else (40, 40, 240)
                mode_tag = f"{backend_label} | {'IDLE' if skipped_last else f'{args.fps:.1f} FPS'}"
                cv2.putText(vis, mode_tag, (18, h_frame - 70), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (180, 180, 180), 1, cv2.LINE_AA)
                cv2.putText(vis, f"Frame Score: {frame_str}", (18, h_frame - 46), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2)
                cv2.putText(vis, f"Rolling Avg: {avg_str}", (18, h_frame - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.56, bar_color, 2)
                cv2.imshow("SpineGuard Live", vis)
                if (cv2.waitKey(30) & 0xFF) in (ord("q"), ord("Q"), 27):
                    break
            else:
                sleep_s = max(0.05, interval - (time.monotonic() - last_tick))
                time.sleep(sleep_s)
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if not args.no_preview:
            cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
