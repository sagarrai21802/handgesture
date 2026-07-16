"""
renderer.py – All visual state and drawing logic for hand-gesture-canvas.

New in v2:
  • Rocket-tail mode (default): trail fades by TIME – newest = thick & bright,
    older = thin & invisible, like a comet tail.
  • Permanent mode (toggle P): strokes accumulate on a persistent canvas layer.
  • Rectangle gesture: both hands pinching simultaneously draws a resizable
    rectangle with a randomly chosen colour from a palette.
"""

from __future__ import annotations

import colorsys
import math
import random
import time
import urllib.request
from collections import deque
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from config import (
    TRAIL_MAX_LENGTH,
    SMOOTHING_ALPHA,
    MIN_TRAIL_DISTANCE,
    PINCH_THRESHOLD_RATIO,
    PINCH_HOLD_DURATION,
    PINCH_DEBOUNCE_SECONDS,
    LEFT_COLOR_PRIMARY,
    LEFT_COLOR_SECONDARY,
    RIGHT_COLOR_PRIMARY,
    RIGHT_COLOR_SECONDARY,
    CONNECTION_COLOR_FAR,
    CONNECTION_COLOR_MED,
    CONNECTION_COLOR_CLOSE,
    CONNECTION_CLOSE_THRESH,
    CONNECTION_FAR_THRESH,
    HUD_BG_COLOR,
    SHOW_FPS,
    FPS_HISTORY_LEN,
    LANDMARK_RADIUS_NORMAL,
    LANDMARK_RADIUS_TIP,
    FINGERTIP_INDICES,
    CAPTURES_DIR,
    EPHEMERAL_TRAIL_DURATION,
    BRUSH_THICKNESS_MAX,
    RECT_PALETTE,
)
from hand_tracker import DetectedHand, landmark_to_pixel
from gestures import (
    PinchState,
    distance,
    get_index_tip_pixel,
    is_pinching,
    smooth_point,
)

# ---------------------------------------------------------------------------
# Hand skeleton connections (MediaPipe standard)
# ---------------------------------------------------------------------------
HAND_CONNECTIONS: list[tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

LABELS = ("Left", "Right")

# Each trail point: (x_px, y_px, timestamp_seconds)
TrailPoint = tuple[int, int, float]


def _lerp_color(
    c1: tuple[int, int, int],
    c2: tuple[int, int, int],
    t: float,
) -> tuple[int, int, int]:
    """Linear interpolation between two BGR colours. t ∈ [0, 1]."""
    t = max(0.0, min(1.0, t))
    return (
        int(c1[0] + (c2[0] - c1[0]) * t),
        int(c1[1] + (c2[1] - c1[1]) * t),
        int(c1[2] + (c2[2] - c1[2]) * t),
    )


def _hue_bgr(hue: float, sat: float = 0.92, val: float = 1.0) -> tuple[int, int, int]:
    """Convert HSV hue (0-1) to BGR tuple."""
    r, g, b = colorsys.hsv_to_rgb(hue % 1.0, sat, val)
    return (int(b * 255), int(g * 255), int(r * 255))


def _load_internet_images() -> list[np.ndarray]:
    """
    Downloads high-quality images from the internet (Picsum) for the rectangle.
    Caches them locally so startup is instant next time.
    """
    cache_dir = Path(__file__).parent / "image_cache"
    cache_dir.mkdir(exist_ok=True)

    imgs: list[np.ndarray] = []
    # Selected cool nature/abstract image IDs from picsum.photos
    image_ids = ["1045", "1011", "1023", "1041", "1050", "1067"]

    for idx in image_ids:
        filepath = cache_dir / f"{idx}.jpg"
        if not filepath.exists():
            url = f"https://picsum.photos/id/{idx}/640/360"
            try:
                print(f"[renderer] Downloading image {idx} from internet...")
                urllib.request.urlretrieve(url, str(filepath))
            except Exception as e:
                print(f"[renderer] Failed to download {url}: {e}")
                continue

        img = cv2.imread(str(filepath))
        if img is not None:
            imgs.append(img)

    # Fallback to a generated pattern if offline and cache is empty
    if not imgs:
        Y, X = np.mgrid[0:360, 0:640].astype(np.float32)
        fallback = cv2.applyColorMap(((X / 640) * 255).astype(np.uint8), cv2.COLORMAP_JET)
        imgs.append(fallback)

    return imgs


class CanvasRenderer:
    """
    Owns all visual/canvas state.

    Draw mode:
      "ephemeral" (default) – rocket-tail: trail fades by age; nothing persists.
      "permanent"           – strokes accumulate on a persistent canvas layer.
    """

    def __init__(self) -> None:
        # Trail deques now store (x, y, timestamp)
        self._trails: dict[str, deque[TrailPoint]] = {
            label: deque(maxlen=TRAIL_MAX_LENGTH) for label in LABELS
        }
        self._drawing_enabled: dict[str, bool] = {label: True for label in LABELS}
        self._smoothed_tips: dict[str, Optional[tuple[int, int]]] = {
            label: None for label in LABELS
        }
        self._pinch_states: dict[str, PinchState] = {
            label: PinchState() for label in LABELS
        }
        self._fps_history: deque[float] = deque(maxlen=FPS_HISTORY_LEN)
        self._last_frame_time: float = time.perf_counter()

        # Status overlay
        self._status_msg: str = ""
        self._status_until: float = 0.0

        # Draw mode: "ephemeral" or "permanent"
        self._draw_mode: str = "ephemeral"

        # Persistent canvas – lazy-initialised on first frame
        self._permanent_canvas: Optional[np.ndarray] = None

        # Rectangle gesture state
        self._rect_active: bool = False
        self._rect_color_idx: int = 0   # legacy (kept for handle_gestures)

        # Rectangle image slideshow
        self._rect_images: list[np.ndarray] = _load_internet_images()
        self._rect_img_idx: int = 0           # current image index
        self._rect_img_prev: int = 0          # previous image (for crossfade)
        self._rect_img_switch: float = 0.0    # time of last image switch
        self._rect_img_interval: float = 2.0  # seconds per image
        self._rect_hue: float = 0.0           # current cycling border hue

    # ------------------------------------------------------------------
    # Properties exposed for main.py
    # ------------------------------------------------------------------

    @property
    def draw_mode(self) -> str:
        return self._draw_mode

    @property
    def permanent_canvas(self) -> Optional[np.ndarray]:
        return self._permanent_canvas

    # ------------------------------------------------------------------
    # FPS
    # ------------------------------------------------------------------

    def tick_fps(self) -> float:
        """Call once per frame. Returns moving-average FPS."""
        now = time.perf_counter()
        delta = now - self._last_frame_time
        self._last_frame_time = now
        if delta > 0:
            self._fps_history.append(1.0 / delta)
        return sum(self._fps_history) / len(self._fps_history) if self._fps_history else 0.0

    # ------------------------------------------------------------------
    # 1. Draw hand skeleton
    # ------------------------------------------------------------------

    def draw_hand_skeleton(self, frame: np.ndarray, hand: DetectedHand) -> None:
        """Draw 21 landmarks and connections for one hand."""
        h, w = frame.shape[:2]
        color = LEFT_COLOR_PRIMARY if hand.label == "Left" else RIGHT_COLOR_PRIMARY
        dim_color = LEFT_COLOR_SECONDARY if hand.label == "Left" else RIGHT_COLOR_SECONDARY

        for s, e in HAND_CONNECTIONS:
            if s < len(hand.landmarks) and e < len(hand.landmarks):
                p1 = landmark_to_pixel(hand.landmarks[s], w, h)
                p2 = landmark_to_pixel(hand.landmarks[e], w, h)
                cv2.line(frame, p1, p2, dim_color, 2, cv2.LINE_AA)

        for idx, lm in enumerate(hand.landmarks):
            px, py = landmark_to_pixel(lm, w, h)
            r = LANDMARK_RADIUS_TIP if idx in FINGERTIP_INDICES else LANDMARK_RADIUS_NORMAL
            cv2.circle(frame, (px, py), r, color, -1, cv2.LINE_AA)
            cv2.circle(frame, (px, py), r, (255, 255, 255), 1, cv2.LINE_AA)

    # ------------------------------------------------------------------
    # 2. Update trails (stores timestamps for rocket-tail effect)
    # ------------------------------------------------------------------

    def update_trail(
        self,
        hand: DetectedHand,
        frame_width: int,
        frame_height: int,
        now: float,
    ) -> None:
        """
        Append the smoothed index-fingertip position (with timestamp) to the trail.
        In permanent mode also paints the stroke onto the persistent canvas.
        """
        label = hand.label
        if label not in LABELS:
            return

        raw_tip = get_index_tip_pixel(hand, frame_width, frame_height)
        smoothed = smooth_point(self._smoothed_tips[label], raw_tip, SMOOTHING_ALPHA)
        self._smoothed_tips[label] = smoothed

        if not self._drawing_enabled[label]:
            return

        trail = self._trails[label]
        if trail:
            lx, ly, _ = trail[-1]
            if distance((lx, ly), smoothed) < MIN_TRAIL_DISTANCE:
                return  # suppress near-duplicate

        trail.append((smoothed[0], smoothed[1], now))

        # In permanent mode: paint directly onto the persistent canvas
        if self._draw_mode == "permanent" and self._permanent_canvas is not None:
            c_primary = LEFT_COLOR_PRIMARY if label == "Left" else RIGHT_COLOR_PRIMARY
            pts = list(trail)
            if len(pts) >= 2:
                prev_x, prev_y, _ = pts[-2]
                thick = max(2, BRUSH_THICKNESS_MAX // 2)
                cv2.line(
                    self._permanent_canvas,
                    (prev_x, prev_y), smoothed,
                    c_primary, thick, cv2.LINE_AA,
                )

    # ------------------------------------------------------------------
    # 3. Draw trails  (rocket-tail + permanent canvas blending)
    # ------------------------------------------------------------------

    def draw_trails(self, overlay: np.ndarray, now: float) -> None:
        """
        Rocket-tail ephemeral mode
        ──────────────────────────
        Each trail point carries its creation timestamp.
        Points older than EPHEMERAL_TRAIL_DURATION are invisible.
        Newest point = thickest & brightest (like the head of a comet).
        The tail behind rapidly thins and fades → rocket effect.

        Permanent mode
        ──────────────
        Persistent canvas is blended first so old strokes stay visible.
        A short ephemeral flash is still drawn for live visual feedback.
        """
        # ---- Lazy-init permanent canvas ----
        if self._permanent_canvas is None:
            h, w = overlay.shape[:2]
            self._permanent_canvas = np.zeros((h, w, 3), dtype=np.uint8)

        # ---- Blend permanent canvas onto overlay ----
        # Use a mask so only painted pixels overwrite the camera feed.
        perm_gray = cv2.cvtColor(self._permanent_canvas, cv2.COLOR_BGR2GRAY)
        _, perm_mask = cv2.threshold(perm_gray, 1, 255, cv2.THRESH_BINARY)
        np.copyto(overlay,
                  self._permanent_canvas,
                  where=(perm_mask[:, :, np.newaxis] > 0))

        # ---- Draw each hand's ephemeral trail ----
        for label in LABELS:
            trail = self._trails[label]
            pts = list(trail)
            if len(pts) < 2:
                continue

            c_primary = LEFT_COLOR_PRIMARY if label == "Left" else RIGHT_COLOR_PRIMARY
            c_secondary = LEFT_COLOR_SECONDARY if label == "Left" else RIGHT_COLOR_SECONDARY

            # Ephemeral mode: full EPHEMERAL_TRAIL_DURATION fade window
            # Permanent mode: shorter flash (half) just for feedback
            fade_dur = (
                EPHEMERAL_TRAIL_DURATION
                if self._draw_mode == "ephemeral"
                else EPHEMERAL_TRAIL_DURATION * 0.45
            )

            # Filter to only recent points
            visible = [(x, y, t) for x, y, t in pts if now - t < fade_dur]
            if len(visible) < 2:
                continue

            for i in range(1, len(visible)):
                x1, y1, t1 = visible[i - 1]
                x2, y2, t2 = visible[i]

                # age_frac: 1.0 = brand-new (bright), 0.0 = about to vanish
                age = now - t2
                age_frac = max(0.0, 1.0 - age / fade_dur)

                color = _lerp_color(c_secondary, c_primary, age_frac)
                thickness = max(1, int(1 + age_frac * BRUSH_THICKNESS_MAX))

                p1 = (int(x1), int(y1))
                p2 = (int(x2), int(y2))

                # Soft glow underneath the sharp line
                glow_ovr = overlay.copy()
                cv2.line(glow_ovr, p1, p2, color, thickness + 10, cv2.LINE_AA)
                cv2.addWeighted(glow_ovr, age_frac * 0.45, overlay, 1 - age_frac * 0.45, 0, overlay)

                # Sharp bright line on top
                cv2.line(overlay, p1, p2, color, thickness, cv2.LINE_AA)

    # ------------------------------------------------------------------
    # 4. Cross-hand connection (suppressed during rectangle mode)
    # ------------------------------------------------------------------

    def draw_cross_hand_connection(
        self,
        overlay: np.ndarray,
        hands_by_label: dict[str, DetectedHand],
        frame_width: int,
        frame_height: int,
        now: float,
    ) -> None:
        """Glowing line between index fingertips of both hands."""
        if self._rect_active:
            return  # rectangle mode takes priority
        if "Left" not in hands_by_label or "Right" not in hands_by_label:
            return

        p_left = get_index_tip_pixel(hands_by_label["Left"], frame_width, frame_height)
        p_right = get_index_tip_pixel(hands_by_label["Right"], frame_width, frame_height)

        diag = math.hypot(frame_width, frame_height)
        dist_norm = distance(p_left, p_right) / diag

        if dist_norm <= CONNECTION_CLOSE_THRESH:
            base_color, base_thick = CONNECTION_COLOR_CLOSE, 6
        elif dist_norm >= CONNECTION_FAR_THRESH:
            base_color, base_thick = CONNECTION_COLOR_FAR, 2
        else:
            t = (dist_norm - CONNECTION_CLOSE_THRESH) / (
                CONNECTION_FAR_THRESH - CONNECTION_CLOSE_THRESH
            )
            base_color = _lerp_color(CONNECTION_COLOR_CLOSE, CONNECTION_COLOR_MED, t)
            base_thick = max(2, int(6 - t * 4))

        pulse = (math.sin(now * 4.0) + 1.0) / 2.0
        thick = max(1, base_thick + int(pulse * 2))
        bright = _lerp_color(base_color, (255, 255, 255), pulse * 0.25)

        glow_ovr = overlay.copy()
        cv2.line(glow_ovr, p_left, p_right, base_color, thick + 8, cv2.LINE_AA)
        cv2.addWeighted(glow_ovr, 0.35, overlay, 0.65, 0, overlay)
        cv2.line(overlay, p_left, p_right, bright, thick, cv2.LINE_AA)

        dist_px = distance(p_left, p_right)
        mid = ((p_left[0] + p_right[0]) // 2, (p_left[1] + p_right[1]) // 2)
        cv2.putText(overlay, f"{int(dist_px)}px", (mid[0] - 20, mid[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, bright, 1, cv2.LINE_AA)

    # ------------------------------------------------------------------
    # 4b. Rectangle gesture
    # ------------------------------------------------------------------

    def draw_rectangle_gesture(
        self,
        overlay: np.ndarray,
        hands_by_label: dict[str, DetectedHand],
        frame_width: int,
        frame_height: int,
        now: float,
    ) -> None:
        """
        Draw a dynamic rectangle between the two index fingertips.

        v3 enhancements:
          • Rectangle size = distance between hands (already automatic).
          • Border hue cycles continuously through the full rainbow.
          • Image slideshow crossfades inside the rectangle every 2 seconds.
          • 6 abstract patterns: rainbow, colour-wheel, plasma, aurora,
            neon stripes, concentric rings.
        """
        if not self._rect_active:
            return
        if "Left" not in hands_by_label or "Right" not in hands_by_label:
            return

        left_tip  = get_index_tip_pixel(hands_by_label["Left"],  frame_width, frame_height)
        right_tip = get_index_tip_pixel(hands_by_label["Right"], frame_width, frame_height)

        # Ensure coordinates are safely within the camera frame bounds
        x1 = max(0, min(left_tip[0], right_tip[0]))
        y1 = max(0, min(left_tip[1], right_tip[1]))
        x2 = min(frame_width, max(left_tip[0], right_tip[0]))
        y2 = min(frame_height, max(left_tip[1], right_tip[1]))

        rect_w = x2 - x1
        rect_h = y2 - y1
        if rect_w < 8 or rect_h < 8:   # too small to draw anything
            return

        # ── Continuous colour cycling (rainbow border) ─────────────────────
        # Hue advances at 0.6 hue-units/second → full rainbow every ~1.7 s
        self._rect_hue = (now * 0.6) % 1.0
        pulse          = (math.sin(now * 7.0) + 1.0) / 2.0
        border_hue     = (self._rect_hue + pulse * 0.08) % 1.0
        color_bgr      = _hue_bgr(border_hue, 0.95, 1.0)
        glow_bgr       = _hue_bgr((border_hue + 0.15) % 1.0, 0.7, 1.0)
        bright_bgr     = _hue_bgr((border_hue + 0.05) % 1.0 , 0.5, 1.0)

        # ── Image slideshow with crossfade ────────────────────────────────
        n_imgs = len(self._rect_images)
        if n_imgs > 0:
            # Switch image every _rect_img_interval seconds
            if now - self._rect_img_switch >= self._rect_img_interval:
                self._rect_img_prev   = self._rect_img_idx
                self._rect_img_idx    = (self._rect_img_idx + 1) % n_imgs
                self._rect_img_switch = now

            # Crossfade progress  0 → 1 over 0.5 s
            t_fade  = min(1.0, (now - self._rect_img_switch) / 0.5)

            curr_img = cv2.resize(
                self._rect_images[self._rect_img_idx],
                (rect_w, rect_h), interpolation=cv2.INTER_LINEAR,
            )
            prev_img = cv2.resize(
                self._rect_images[self._rect_img_prev],
                (rect_w, rect_h), interpolation=cv2.INTER_LINEAR,
            )
            blended_img = cv2.addWeighted(prev_img, 1.0 - t_fade, curr_img, t_fade, 0)

            # Tint the image with the current cycling colour
            tint = np.full_like(blended_img, _hue_bgr(self._rect_hue, 0.4, 1.0))
            blended_img = cv2.addWeighted(blended_img, 0.78, tint, 0.22, 0)

            # Paste image into the rectangle region with 80% opacity
            roi     = overlay[y1:y2, x1:x2]
            img_ovr = overlay.copy()
            img_ovr[y1:y2, x1:x2] = blended_img
            cv2.addWeighted(img_ovr, 0.82, overlay, 0.18, 0, overlay)

        # ── Outer glow border ─────────────────────────────────────────────
        border_thick = 3 + int(pulse * 4)
        glow_ovr = overlay.copy()
        cv2.rectangle(glow_ovr, (x1 - 4, y1 - 4), (x2 + 4, y2 + 4),
                      glow_bgr, border_thick + 10)
        cv2.addWeighted(glow_ovr, 0.40, overlay, 0.60, 0, overlay)

        # ── Sharp animated border ─────────────────────────────────────────
        # Hue shifts a little around the perimeter for a rainbow-frame effect
        for side_i, (pt1, pt2) in enumerate([
            ((x1, y1), (x2, y1)),   # top
            ((x2, y1), (x2, y2)),   # right
            ((x2, y2), (x1, y2)),   # bottom
            ((x1, y2), (x1, y1)),   # left
        ]):
            side_hue = (border_hue + side_i * 0.25) % 1.0
            side_col = _hue_bgr(side_hue, 0.95, 1.0)
            cv2.line(overlay, pt1, pt2, side_col, border_thick, cv2.LINE_AA)

        # ── Corner circles at fingertip anchors ───────────────────────────
        for pt in (left_tip, right_tip):
            cv2.circle(overlay, pt, 10, color_bgr, -1, cv2.LINE_AA)
            cv2.circle(overlay, pt, 15, bright_bgr, 2,  cv2.LINE_AA)

        # ── Info labels ───────────────────────────────────────────────────
        mid     = ((x1 + x2) // 2, (y1 + y2) // 2)
        dim_txt = f"{rect_w} x {rect_h}"
        (tw, _), _ = cv2.getTextSize(dim_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.putText(overlay, dim_txt, (mid[0] - tw // 2, mid[1] + rect_h // 2 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color_bgr, 1, cv2.LINE_AA)

        img_name = f"WEB IMAGE {self._rect_img_idx + 1}"
        cv2.putText(overlay, img_name, (x1 + 4, y1 - 8 if y1 > 18 else y2 + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, color_bgr, 1, cv2.LINE_AA)

    # ------------------------------------------------------------------
    # 5. Handle gestures (updated: dual-pinch → rectangle takes priority)
    # ------------------------------------------------------------------

    def handle_gestures(
        self,
        hands_by_label: dict[str, DetectedHand],
        frame_width: int,
        frame_height: int,
        now: float,
    ) -> None:
        """
        Priority:
          1. Both hands pinching simultaneously → rectangle mode.
             Individual pinch FSMs are NOT updated (prevents false toggles).
          2. Single hand pinch → toggle drawing / long-hold clear.
        """
        # Check pinch state for each hand
        left_pinch = (
            "Left" in hands_by_label
            and is_pinching(hands_by_label["Left"], frame_width, frame_height, PINCH_THRESHOLD_RATIO)
        )
        right_pinch = (
            "Right" in hands_by_label
            and is_pinching(hands_by_label["Right"], frame_width, frame_height, PINCH_THRESHOLD_RATIO)
        )
        both_pinching = left_pinch and right_pinch

        if both_pinching:
            if not self._rect_active:
                self._rect_active = True
                self._rect_color_idx = random.randint(0, len(RECT_PALETTE) - 1)
                self._set_status("[ RECT MODE ]", duration=0.6)
            # Reset FSMs so releasing doesn't fire spurious toggles
            for label in LABELS:
                self._pinch_states[label] = PinchState()
            return

        # Exiting rectangle mode
        if self._rect_active:
            self._rect_active = False

        # Individual pinch processing
        for label in LABELS:
            hand = hands_by_label.get(label)
            detected = bool(
                hand and is_pinching(hand, frame_width, frame_height, PINCH_THRESHOLD_RATIO)
            )

            toggle, clear = self._pinch_states[label].update(
                detected=detected,
                now=now,
                hold_duration=PINCH_HOLD_DURATION,
                debounce=PINCH_DEBOUNCE_SECONDS,
            )

            if clear:
                self.clear_trails()
                self._set_status("CANVAS CLEARED", duration=1.2)
                toggle = False

            if toggle:
                self._drawing_enabled[label] = not self._drawing_enabled[label]
                state_str = "DRAWING" if self._drawing_enabled[label] else "PAUSED"
                self._set_status(f"{label.upper()}: {state_str}", duration=1.0)

    # ------------------------------------------------------------------
    # NEW: Toggle draw mode  (bound to P key in main.py)
    # ------------------------------------------------------------------

    def toggle_draw_mode(self) -> str:
        """
        Switch between:
          ephemeral – rocket-tail, fading strokes (default).
          permanent – strokes accumulate on persistent canvas layer.
        """
        if self._draw_mode == "ephemeral":
            self._draw_mode = "permanent"
            self._set_status("MODE → PERMANENT  ✎", duration=1.5)
        else:
            self._draw_mode = "ephemeral"
            self._set_status("MODE → ROCKET TRAIL  🚀", duration=1.5)
        return self._draw_mode

    # ------------------------------------------------------------------
    # 6. HUD
    # ------------------------------------------------------------------

    def draw_hud(self, frame: np.ndarray, hand_count: int, fps: float) -> None:
        """Semi-transparent overlay panel with status info."""
        h, w = frame.shape[:2]
        panel_w, panel_h, margin = 320, 230, 12

        bg = frame.copy()
        cv2.rectangle(bg, (margin, margin),
                      (margin + panel_w, margin + panel_h), HUD_BG_COLOR, -1)
        cv2.addWeighted(bg, 0.65, frame, 0.35, 0, frame)

        font = cv2.FONT_HERSHEY_SIMPLEX
        x0, y0, line_h = margin + 10, margin + 22, 22

        def put(text: str, row: int, color=(220, 220, 220), scale=0.54) -> None:
            cv2.putText(frame, text, (x0, y0 + row * line_h),
                        font, scale, color, 1, cv2.LINE_AA)

        row = 0
        if SHOW_FPS:
            put(f"FPS: {fps:.1f}", row, (80, 220, 80)); row += 1

        put(f"Hands: {hand_count}", row); row += 1

        l_state = "DRAW" if self._drawing_enabled["Left"] else "PAUSED"
        r_state = "DRAW" if self._drawing_enabled["Right"] else "PAUSED"
        put(f"Left:  {l_state}", row, LEFT_COLOR_PRIMARY); row += 1
        put(f"Right: {r_state}", row, RIGHT_COLOR_PRIMARY); row += 1

        mode_color = (0, 200, 255) if self._draw_mode == "permanent" else (200, 200, 60)
        mode_label = "PERMANENT  ✎" if self._draw_mode == "permanent" else "ROCKET TRAIL  ✨"
        put(f"Mode:  {mode_label}", row, mode_color); row += 1

        if self._rect_active:
            put("● RECT MODE ACTIVE", row, (100, 100, 255)); row += 1

        put("──────────────────────────", row, (70, 70, 70), 0.38); row += 1
        put("Q/ESC:quit  P:toggle mode", row, (140, 140, 140), 0.42); row += 1
        put("C:clear  R:reset  S:shot", row, (140, 140, 140), 0.42); row += 1
        put("Dual-pinch: draw rectangle", row, (140, 140, 140), 0.42)

        # Transient status centre-screen
        now = time.perf_counter()
        if self._status_msg and now < self._status_until:
            remaining = self._status_until - now
            alpha = min(1.0, remaining / 0.3)
            txt = self._status_msg
            (tw, th), _ = cv2.getTextSize(txt, font, 1.1, 2)
            tx, ty = (w - tw) // 2, h // 2
            bg_ovr = frame.copy()
            cv2.rectangle(bg_ovr, (tx - 16, ty - th - 12),
                          (tx + tw + 16, ty + 12), (20, 20, 20), -1)
            cv2.addWeighted(bg_ovr, 0.7 * alpha, frame, 1 - 0.7 * alpha, 0, frame)
            cv2.putText(frame, txt, (tx, ty), font, 1.1,
                        (0, int(220 * alpha), int(255 * alpha)), 2, cv2.LINE_AA)

        self._draw_pinch_progress(frame, now)

    # ------------------------------------------------------------------
    # 7. Clear trails  (also wipes permanent canvas)
    # ------------------------------------------------------------------

    def clear_trails(self) -> None:
        for label in LABELS:
            self._trails[label].clear()
        if self._permanent_canvas is not None:
            self._permanent_canvas[:] = 0

    # ------------------------------------------------------------------
    # 8. Reset
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Clear everything and return to default ephemeral mode."""
        self.clear_trails()
        for label in LABELS:
            self._drawing_enabled[label] = True
            self._smoothed_tips[label] = None
            self._pinch_states[label] = PinchState()
        self._draw_mode = "ephemeral"
        self._rect_active = False
        self._set_status("RESET", duration=1.0)

    # ------------------------------------------------------------------
    # 9. Save screenshot
    # ------------------------------------------------------------------

    def save_screenshot(
        self,
        frame: np.ndarray,
        output_directory: str = str(CAPTURES_DIR),
    ) -> str:
        import datetime
        out_dir = Path(output_directory)
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            path = out_dir / f"capture_{ts}.png"
            cv2.imwrite(str(path), frame)
            msg = f"Saved: {path.name}"
            self._set_status(msg, duration=2.0)
            return str(path)
        except Exception as exc:
            msg = f"Save failed: {exc}"
            self._set_status(msg, duration=2.0)
            return msg

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _set_status(self, msg: str, duration: float = 1.0) -> None:
        self._status_msg = msg
        self._status_until = time.perf_counter() + duration

    def _draw_pinch_progress(self, frame: np.ndarray, now: float) -> None:
        """Small hold-progress bar near bottom-right so user knows when clear fires."""
        h, w = frame.shape[:2]
        positions = {"Left": (w - 80, h - 30), "Right": (w - 180, h - 30)}
        for label, pos in positions.items():
            frac = self._pinch_states[label].pinch_held_fraction(now, PINCH_HOLD_DURATION)
            if frac <= 0:
                continue
            bar_w, bar_h = 60, 8
            x0, y0 = pos[0] - bar_w // 2, pos[1]
            cv2.rectangle(frame, (x0, y0), (x0 + bar_w, y0 + bar_h), (40, 40, 40), -1)
            fill_color = (0, int(200 * frac), int(255 * (1 - frac)))
            cv2.rectangle(frame, (x0, y0),
                          (x0 + int(bar_w * frac), y0 + bar_h), fill_color, -1)
            cv2.putText(frame, f"{label[0]}-hold", (x0, y0 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, fill_color, 1, cv2.LINE_AA)
