"""
hand_tracker.py – Wraps MediaPipe HandLandmarker (VIDEO mode).

Responsibilities:
  • Ensure the model file exists, downloading it automatically if not.
  • Run inference on each BGR frame with a monotonic millisecond timestamp.
  • Return a list of DetectedHand dataclasses with normalized landmarks.
"""

from __future__ import annotations

import urllib.request
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from config import (
    MODEL_PATH,
    MODEL_URL,
    MAX_HANDS,
    DETECTION_CONFIDENCE,
    PRESENCE_CONFIDENCE,
    TRACKING_CONFIDENCE,
)


# ---------------------------------------------------------------------------
# Public data classes
# ---------------------------------------------------------------------------

@dataclass
class Landmark:
    """Normalized (0–1) hand landmark coordinate."""
    x: float
    y: float
    z: float


@dataclass
class DetectedHand:
    """All data for a single detected hand."""
    label: str              # "Left" or "Right"
    score: float            # Handedness confidence
    landmarks: list[Landmark]


# ---------------------------------------------------------------------------
# Pixel-coordinate helper (module-level, no duplication)
# ---------------------------------------------------------------------------

def landmark_to_pixel(
    landmark: Landmark,
    frame_width: int,
    frame_height: int,
) -> tuple[int, int]:
    """Convert a normalized Landmark to pixel (x, y) coordinates."""
    return (
        int(landmark.x * frame_width),
        int(landmark.y * frame_height),
    )


# ---------------------------------------------------------------------------
# Model download helper
# ---------------------------------------------------------------------------

def _ensure_model(model_path: Path, url: str) -> None:
    """Download the HandLandmarker .task model if it is not already present."""
    if model_path.exists():
        return

    model_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[hand_tracker] Model not found at {model_path}")
    print(f"[hand_tracker] Downloading from {url} …")
    try:
        urllib.request.urlretrieve(url, model_path)
        print(f"[hand_tracker] Model saved to {model_path}")
    except Exception as exc:
        print(f"[hand_tracker] ERROR: Could not download model: {exc}", file=sys.stderr)
        raise RuntimeError(
            f"MediaPipe model download failed.\n"
            f"URL: {url}\n"
            f"Destination: {model_path}\n"
            f"Check your internet connection or place the file manually."
        ) from exc


# ---------------------------------------------------------------------------
# Main tracker class
# ---------------------------------------------------------------------------

class HandTracker:
    """
    Thin wrapper around MediaPipe HandLandmarker running in VIDEO mode.

    Usage:
        tracker = HandTracker()
        hands = tracker.detect(bgr_frame, timestamp_ms)
        tracker.close()
    """

    def __init__(self) -> None:
        _ensure_model(MODEL_PATH, MODEL_URL)

        base_options = mp_python.BaseOptions(
            model_asset_path=str(MODEL_PATH)
        )
        options = mp_vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=MAX_HANDS,
            min_hand_detection_confidence=DETECTION_CONFIDENCE,
            min_hand_presence_confidence=PRESENCE_CONFIDENCE,
            min_tracking_confidence=TRACKING_CONFIDENCE,
        )
        self._landmarker = mp_vision.HandLandmarker.create_from_options(options)
        print("[hand_tracker] HandLandmarker initialized (VIDEO mode).")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(self, bgr_frame, timestamp_ms: int) -> list[DetectedHand]:
        """
        Run hand detection on a single BGR frame.

        Args:
            bgr_frame:    OpenCV BGR numpy array.
            timestamp_ms: Monotonically increasing timestamp in milliseconds.

        Returns:
            List of DetectedHand (may be empty).
        """
        import cv2
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        try:
            result = self._landmarker.detect_for_video(mp_image, timestamp_ms)
        except Exception as exc:
            # Log but don't crash — the camera feed continues
            print(f"[hand_tracker] detect error: {exc}", file=sys.stderr)
            return []

        return self._parse_result(result)

    def close(self) -> None:
        """Release MediaPipe resources."""
        try:
            self._landmarker.close()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Internal parsing
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_result(result) -> list[DetectedHand]:
        """Convert raw MediaPipe result into DetectedHand objects."""
        hands: list[DetectedHand] = []

        if not result or not result.hand_landmarks:
            return hands

        handedness_list = result.handedness or []
        landmark_lists = result.hand_landmarks or []

        for idx, lm_list in enumerate(landmark_lists):
            # Safely retrieve handedness
            label = "Unknown"
            score = 0.0
            if idx < len(handedness_list) and handedness_list[idx]:
                cat = handedness_list[idx][0]
                label = cat.category_name  # "Left" or "Right"
                score = cat.score

            landmarks = [
                Landmark(x=lm.x, y=lm.y, z=lm.z)
                for lm in lm_list
            ]
            hands.append(DetectedHand(label=label, score=score, landmarks=landmarks))

        return hands
