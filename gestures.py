"""
gestures.py – Pure geometry utilities and gesture state tracking.

All functions are stateless helpers except PinchState which is a dataclass
that renderer.py instantiates per hand.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Optional

from hand_tracker import DetectedHand, Landmark, landmark_to_pixel


# ---------------------------------------------------------------------------
# Basic geometry
# ---------------------------------------------------------------------------

def distance(point_a: tuple[float, float], point_b: tuple[float, float]) -> float:
    """Euclidean distance between two 2-D points."""
    dx = point_a[0] - point_b[0]
    dy = point_a[1] - point_b[1]
    return math.hypot(dx, dy)


def get_hand_scale(
    hand: DetectedHand,
    frame_width: int,
    frame_height: int,
) -> float:
    """
    Return a scale value (pixels) representing hand size.

    Uses the distance between wrist (landmark 0) and middle-finger MCP
    (landmark 9) — a stable, orientation-independent palm measure.
    """
    if len(hand.landmarks) < 10:
        return 1.0  # fallback: avoid division by zero downstream

    wrist = landmark_to_pixel(hand.landmarks[0], frame_width, frame_height)
    mid_mcp = landmark_to_pixel(hand.landmarks[9], frame_width, frame_height)
    return max(distance(wrist, mid_mcp), 1.0)


def is_pinching(
    hand: DetectedHand,
    frame_width: int,
    frame_height: int,
    threshold_ratio: float,
) -> bool:
    """
    Detect a pinch gesture between thumb tip (4) and index tip (8).

    The threshold is relative to hand scale so it works at any distance
    from the camera.
    """
    if len(hand.landmarks) < 9:
        return False

    thumb_tip = landmark_to_pixel(hand.landmarks[4], frame_width, frame_height)
    index_tip = landmark_to_pixel(hand.landmarks[8], frame_width, frame_height)
    pinch_dist = distance(thumb_tip, index_tip)
    hand_scale = get_hand_scale(hand, frame_width, frame_height)
    threshold = hand_scale * threshold_ratio
    return pinch_dist < threshold


def smooth_point(
    previous_point: Optional[tuple[int, int]],
    new_point: tuple[int, int],
    alpha: float,
) -> tuple[int, int]:
    """
    Exponential moving average smoothing between two pixel points.

    alpha=0 → no smoothing (use new_point immediately)
    alpha=1 → frozen (never update)
    """
    if previous_point is None:
        return new_point
    sx = int(alpha * previous_point[0] + (1 - alpha) * new_point[0])
    sy = int(alpha * previous_point[1] + (1 - alpha) * new_point[1])
    return (sx, sy)


def calculate_velocity(
    previous_point: tuple[float, float],
    current_point: tuple[float, float],
    delta_seconds: float,
) -> float:
    """
    Pixel-per-second speed between two points over a time interval.

    Returns 0.0 if delta_seconds ≤ 0.
    """
    if delta_seconds <= 0:
        return 0.0
    return distance(previous_point, current_point) / delta_seconds


def get_index_tip_pixel(
    hand: DetectedHand,
    frame_width: int,
    frame_height: int,
) -> tuple[int, int]:
    """Return the pixel position of the index-finger tip (landmark 8)."""
    return landmark_to_pixel(hand.landmarks[8], frame_width, frame_height)


# ---------------------------------------------------------------------------
# PinchState – tracks per-hand pinch lifecycle
# ---------------------------------------------------------------------------

@dataclass
class PinchState:
    """
    Tracks the full lifecycle of a pinch gesture for one hand.

    Fields:
        is_pinching:        True while a pinch is actively detected.
        pinch_start_time:   Monotonic timestamp when pinch began (None if not pinching).
        clear_fired:        True if the long-hold clear action has already triggered
                            during this pinch; prevents re-triggering.
        last_toggle_time:   Monotonic timestamp of the last drawing-toggle action.
                            Used for debounce so one physical pinch = one toggle.
    """
    is_pinching: bool = False
    pinch_start_time: Optional[float] = None
    clear_fired: bool = False
    last_toggle_time: float = field(default_factory=lambda: 0.0)

    def update(
        self,
        detected: bool,
        now: float,
        hold_duration: float,
        debounce: float,
    ) -> tuple[bool, bool]:
        """
        Feed the current pinch detection result and return action signals.

        Returns:
            (toggle_drawing, clear_canvas)
              toggle_drawing – True once per pinch-start (after debounce)
              clear_canvas   – True once when hold exceeds hold_duration
        """
        toggle_drawing = False
        clear_canvas = False

        if detected:
            if not self.is_pinching:
                # Rising edge: pinch just started
                self.is_pinching = True
                self.pinch_start_time = now
                self.clear_fired = False

                # Fire toggle only if enough time has passed since last toggle
                if (now - self.last_toggle_time) >= debounce:
                    toggle_drawing = True
                    self.last_toggle_time = now

            else:
                # Continuing pinch: check for long-hold clear
                held_for = now - (self.pinch_start_time or now)
                if held_for >= hold_duration and not self.clear_fired:
                    clear_canvas = True
                    self.clear_fired = True

        else:
            # Falling edge: pinch released
            self.is_pinching = False
            self.pinch_start_time = None

        return toggle_drawing, clear_canvas

    def pinch_held_fraction(self, now: float, hold_duration: float) -> float:
        """
        0.0→1.0 progress of the current pinch hold toward triggering clear.
        Useful for drawing a progress indicator.
        """
        if not self.is_pinching or self.pinch_start_time is None:
            return 0.0
        return min((now - self.pinch_start_time) / hold_duration, 1.0)
