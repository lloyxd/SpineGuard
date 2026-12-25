"""Capture webcam images into a folder until a target size (default 5 GB) is reached.

Usage:
    python capture_data.py
    python capture_data.py --output data/raw --max-gb 5.0 --interval 2.0
    python capture_data.py --no-preview
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2


BYTES_PER_GB = 1024 ** 3
BYTES_PER_MB = 1024 ** 2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Capture webcam photos until the output folder reaches the target size."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/raw"),
        help="Folder to save captured images (default: data/raw)",
    )
    parser.add_argument(
        "--max-gb",
        type=float,
        default=5.0,
        help="Stop once the output folder reaches this size in GB (default: 5.0)",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=2.0,
        help="Seconds between captures (default: 2.0)",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Webcam device index (default: 0)",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=None,
        help="Optional capture width in pixels",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=None,
        help="Optional capture height in pixels",
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=90,
        help="JPEG quality 1-100 (default: 90)",
    )
    parser.add_argument(
        "--no-preview",
        action="store_true",
        help="Run without opening a webcam preview window",
    )
    args = parser.parse_args()

    if args.max_gb <= 0:
        parser.error("--max-gb must be greater than 0")
    if args.interval < 0:
        parser.error("--interval must be 0 or greater")
    if not 1 <= args.jpeg_quality <= 100:
        parser.error("--jpeg-quality must be between 1 and 100")

    return args


def get_folder_stats(folder: Path) -> tuple[int, int]:
    """Return (total_bytes, file_count) for all files inside folder."""
    total_bytes = 0
    file_count = 0
    if not folder.exists():
        return 0, 0
    for root, _, files in os.walk(folder):
        for name in files:
            path = os.path.join(root, name)
            try:
                total_bytes += os.path.getsize(path)
                file_count += 1
            except OSError:
                pass
    return total_bytes, file_count


def open_camera(index: int, width: int | None, height: int | None) -> cv2.VideoCapture:
    """Open the webcam, preferring DirectShow on Windows for faster startup."""
    backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if sys.platform == "win32" else [cv2.CAP_ANY]

    for backend in backends:
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            if width is not None:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            if height is not None:
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            # Warm up auto-exposure / white balance
            ok = False
            for _ in range(5):
                ok, _ = cap.read()
                if ok:
                    time.sleep(0.05)
            if ok:
                return cap
        cap.release()

    raise RuntimeError(
        f"Could not open webcam at index {index}. "
        "Check that the camera is connected and not in use by another app."
    )


def format_size(num_bytes: int) -> str:
    if num_bytes >= BYTES_PER_GB:
        return f"{num_bytes / BYTES_PER_GB:.2f} GB"
    return f"{num_bytes / BYTES_PER_MB:.1f} MB"


def draw_hud(
    frame,
    total_bytes: int,
    target_bytes: int,
    saved_total: int,
    paused: bool,
):
    display = frame.copy()
    pct = min(100.0, (total_bytes / target_bytes) * 100.0)
    status = "PAUSED" if paused else "CAPTURING"
    color = (0, 165, 255) if paused else (0, 220, 0)

    lines = [
        f"Status: {status}",
        f"Size:   {format_size(total_bytes)} / {format_size(target_bytes)} ({pct:.1f}%)",
        f"Images: {saved_total}",
        "[P] Pause/Resume   [Q / ESC] Quit",
    ]

    cv2.rectangle(display, (10, 10), (470, 125), (0, 0, 0), -1)
    for i, text in enumerate(lines):
        line_color = color if i == 0 else (255, 255, 255)
        cv2.putText(
            display,
            text,
            (20, 35 + i * 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            line_color,
            2,
            cv2.LINE_AA,
        )
    return display


def save_frame(frame, output_dir: Path, jpeg_quality: int) -> tuple[Path, int]:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    filepath = output_dir / f"posture_{timestamp}.jpg"
    counter = 1
    while filepath.exists():
        filepath = output_dir / f"posture_{timestamp}_{counter}.jpg"
        counter += 1

    ok, encoded = cv2.imencode(
        ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality]
    )
    if not ok:
        raise RuntimeError("Failed to encode frame as JPEG.")

    data = encoded.tobytes()
    filepath.write_bytes(data)
    return filepath, len(data)


def main() -> int:
    args = parse_args()
    output_dir: Path = args.output
    output_dir.mkdir(parents=True, exist_ok=True)

    target_bytes = int(args.max_gb * BYTES_PER_GB)
    total_bytes, existing_files = get_folder_stats(output_dir)

    print(f"Output folder: {output_dir.resolve()}")
    print(f"Current size:  {format_size(total_bytes)} ({existing_files} files)")
    print(f"Target size:   {format_size(target_bytes)}")
    print(f"Interval:      {args.interval}s | JPEG quality: {args.jpeg_quality}")

    if total_bytes >= target_bytes:
        print("Target size already reached. Nothing to capture.")
        return 0

    cap = open_camera(args.camera, args.width, args.height)
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Camera {args.camera} ready at {actual_w}x{actual_h}.")
    if args.no_preview:
        print("Running in headless mode. Press Ctrl+C to stop.")
    else:
        print("Preview window active: press 'p' to pause/resume, 'q' or ESC to quit.")

    paused = False
    session_saved = 0
    total_files = existing_files
    last_capture_time = 0.0
    consecutive_failures = 0

    try:
        while total_bytes < target_bytes:
            ok, frame = cap.read()
            if not ok or frame is None:
                consecutive_failures += 1
                if consecutive_failures >= 30:
                    print("\nError: lost webcam feed.", file=sys.stderr)
                    return 1
                time.sleep(0.05)
                continue
            consecutive_failures = 0

            now = time.monotonic()
            if not paused and (now - last_capture_time) >= args.interval:
                _, written = save_frame(frame, output_dir, args.jpeg_quality)
                total_bytes += written
                session_saved += 1
                total_files += 1
                last_capture_time = now

                pct = min(100.0, (total_bytes / target_bytes) * 100.0)
                print(
                    f"\rCaptured: {total_files} total (+{session_saved} this session) | "
                    f"{format_size(total_bytes)} / {format_size(target_bytes)} ({pct:.2f}%)",
                    end="",
                    flush=True,
                )

            if not args.no_preview:
                hud = draw_hud(frame, total_bytes, target_bytes, total_files, paused)
                cv2.imshow("SpineGuard - Data Capture", hud)
                key = cv2.waitKey(30) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    print("\nStopped by user.")
                    break
                if key in (ord("p"), ord("P")):
                    paused = not paused
                    state = "Paused" if paused else "Resumed"
                    print(f"\n{state}.")
            else:
                sleep_time = max(0.01, min(0.1, args.interval - (time.monotonic() - last_capture_time)))
                time.sleep(sleep_time)

        if total_bytes >= target_bytes:
            print(f"\nDone! Reached target size ({format_size(total_bytes)}, {total_files} images).")

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        cap.release()
        if not args.no_preview:
            cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
