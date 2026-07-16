"""
main.py – Application entry point for hand-gesture-canvas.

Frame processing order (per loop iteration):
  1.  Capture BGR frame
  2.  Flip horizontally (selfie mirror)
  3.  Detect hands (HandTracker)
  4.  Build hands_by_label dict
  5.  Handle gestures (pinch)
  6.  Draw skeletons
  7.  Update trails
  8.  Draw trails + cross-hand connection on overlay
  9.  Alpha-blend overlay onto frame
  10. Draw HUD
  11. Show frame
  12. Handle keyboard commands
"""

from __future__ import annotations

import sys
import time
from collections import deque

import cv2
import numpy as np

from config import (
    CAMERA_INDEX,
    PREFERRED_WIDTH,
    PREFERRED_HEIGHT,
    FPS_HISTORY_LEN,
)
from hand_tracker import HandTracker, DetectedHand
from renderer import CanvasRenderer

WINDOW_NAME = "Hand Gesture Canvas  |  Q / ESC to quit"


def open_camera(index: int, width: int, height: int) -> cv2.VideoCapture:
    """
    Open the webcam, preferring AVFoundation on macOS.

    Falls back to default backend if AVFoundation fails.
    Returns a ready VideoCapture, or raises RuntimeError.
    """
    backends = []
    if sys.platform == "darwin":
        backends.append((cv2.CAP_AVFOUNDATION, "AVFoundation"))
    backends.append((cv2.CAP_ANY, "Default"))

    cap: cv2.VideoCapture | None = None
    for backend, name in backends:
        candidate = cv2.VideoCapture(index, backend)
        if candidate.isOpened():
            candidate.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            candidate.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            cap = candidate
            print(f"[main] Camera opened with {name} backend (index={index})")
            break
        candidate.release()

    if cap is None or not cap.isOpened():
        raise RuntimeError(
            f"Could not open camera at index {index}.\n\n"
            "macOS camera-permission troubleshooting:\n"
            "  1. Open System Settings → Privacy & Security → Camera.\n"
            "  2. Enable access for Terminal, iTerm, VS Code, or the Python launcher.\n"
            "  3. If the app appears but is toggled OFF, toggle it ON and restart.\n"
            "  4. Try a different camera index: pass --camera 1 or --camera 2.\n"
        )
    return cap


def build_fps_counter(history_len: int = FPS_HISTORY_LEN):
    """Return a closure that computes moving-average FPS."""
    times: deque[float] = deque(maxlen=history_len)
    last = [time.perf_counter()]

    def tick() -> float:
        now = time.perf_counter()
        dt = now - last[0]
        last[0] = now
        if dt > 0:
            times.append(1.0 / dt)
        return sum(times) / len(times) if times else 0.0

    return tick


def print_startup_info() -> None:
    print()
    print("=" * 58)
    print("  Hand Gesture Canvas – macOS Apple Silicon")
    print("=" * 58)
    print("  Controls:")
    print("    Q / ESC  – quit")
    print("    C        – clear trails")
    print("    R        – reset all drawing states")
    print("    S        – save screenshot")
    print()
    print("  Gestures:")
    print("    Pinch (thumb + index)  – toggle drawing on/off")
    print("    Hold pinch 0.8 s       – clear all trails")
    print("=" * 58)
    print()


def main() -> None:
    print_startup_info()

    # ------------------------------------------------------------------ setup
    try:
        tracker = HandTracker()
    except RuntimeError as exc:
        print(f"[main] FATAL: {exc}", file=sys.stderr)
        sys.exit(1)

    try:
        cap = open_camera(CAMERA_INDEX, PREFERRED_WIDTH, PREFERRED_HEIGHT)
    except RuntimeError as exc:
        tracker.close()
        print(f"[main] FATAL: {exc}", file=sys.stderr)
        sys.exit(1)

    renderer = CanvasRenderer()
    fps_tick = build_fps_counter()

    # Actual frame dimensions after camera initialises
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[main] Frame size: {frame_w}×{frame_h}")

    # Monotonic start time for MediaPipe timestamps
    t_start = time.perf_counter()

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, frame_w, frame_h)

    screenshot_msg: str = ""
    screenshot_until: float = 0.0

    try:
        while True:
            # --------------------------------------------------------- 1. Capture
            ret, frame = cap.read()
            if not ret or frame is None:
                print("[main] WARNING: Empty frame received – retrying.")
                time.sleep(0.01)
                continue

            # --------------------------------------------------------- 2. Flip
            frame = cv2.flip(frame, 1)   # horizontal mirror

            # Refresh actual dims (usually constant, but safe to re-read)
            fh, fw = frame.shape[:2]

            # --------------------------------------------------------- 3. Detect
            ts_ms = int((time.perf_counter() - t_start) * 1000)
            detected_hands: list[DetectedHand] = tracker.detect(frame, ts_ms)

            # --------------------------------------------------------- 4. Build dict
            hands_by_label: dict[str, DetectedHand] = {}
            for hand in detected_hands:
                # In a mirrored view, MediaPipe's "Left" maps to the user's left.
                # We keep the label as returned since we already flipped the frame
                # before passing to MediaPipe.
                hands_by_label[hand.label] = hand

            # --------------------------------------------------------- 5. Gestures
            now = time.perf_counter()
            renderer.handle_gestures(hands_by_label, fw, fh, now)

            # --------------------------------------------------------- 6. Skeletons
            for hand in hands_by_label.values():
                renderer.draw_hand_skeleton(frame, hand)

            # --------------------------------------------------------- 7. Update trails
            for hand in hands_by_label.values():
                renderer.update_trail(hand, fw, fh, now)

            # --------------------------------------------------------- 8. Overlay
            overlay = frame.copy()
            renderer.draw_trails(overlay, now)                                     # rocket-tail / permanent
            renderer.draw_cross_hand_connection(overlay, hands_by_label, fw, fh, now)
            renderer.draw_rectangle_gesture(overlay, hands_by_label, fw, fh, now) # dual-pinch rect

            # --------------------------------------------------------- 9. Blend
            cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)

            # --------------------------------------------------------- 10. HUD
            fps = fps_tick()
            renderer.draw_hud(frame, len(hands_by_label), fps)

            # --------------------------------------------------------- 11. Show
            cv2.imshow(WINDOW_NAME, frame)

            # --------------------------------------------------------- 12. Keys
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):  # q or Esc
                print("[main] Quit key pressed.")
                break
            elif key == ord("c"):
                renderer.clear_trails()
                print("[main] Trails cleared.")
            elif key == ord("r"):
                renderer.reset()
                print("[main] Reset.")
            elif key == ord("p"):
                mode = renderer.toggle_draw_mode()
                print(f"[main] Draw mode → {mode}")
            elif key == ord("s"):
                path = renderer.save_screenshot(frame)
                print(f"[main] Screenshot: {path}")

    except KeyboardInterrupt:
        print("\n[main] Interrupted by user.")
    finally:
        print("[main] Cleaning up …")
        cap.release()
        cv2.destroyAllWindows()
        tracker.close()
        print("[main] Done.")


if __name__ == "__main__":
    main()
