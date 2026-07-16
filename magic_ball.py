"""
magic_ball.py  –  Summon a glowing energy ball that lives on your hand
=======================================================================
Standalone file inside hand-gesture-canvas/.

How it works
------------
• PINCH  →  summon a glowing ball at your fingertip (pinch again to dismiss).
• The ball is drawn to your PALM by a spring force — it rolls and slides
  as you move your hand, with inertia and friction.
• Move your hand FAST → ball flies off, bounces off screen edges,
  then drifts back toward your palm.
• The ball slowly cycles through colours and its equator/meridian lines
  spin as it rolls, giving a genuine 3-D rotating feel.
• Particles burst out when summoning / dismissing.

Run
---
    source .venv/bin/activate
    python magic_ball.py

Controls
--------
    Pinch (thumb ↔ index)   Summon or dismiss the ball
    Q / ESC                 Quit
"""

from __future__ import annotations

import colorsys
import math
import platform
import random
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

# Reuse the shared hand tracker
sys.path.insert(0, str(Path(__file__).parent))
from hand_tracker import HandTracker, DetectedHand, landmark_to_pixel   # noqa: E402

# ─────────────────────────────────────────────────────────────────────────────
# Tuning constants
# ─────────────────────────────────────────────────────────────────────────────

CAMERA_INDEX   = 0
PREF_W, PREF_H = 1280, 720

BALL_RADIUS    = 48     # base radius in pixels
SPRING_K       = 9.0    # how strongly the ball is attracted to the palm
DAMPING        = 0.84   # velocity decay per physics step (friction)
GRAVITY        = 420.0  # px/s² downward pull when no hand detected
BOUNCE_DAMP    = 0.55   # speed fraction kept after a wall bounce

PINCH_RATIO    = 0.35   # thumb-index / hand_scale  →  pinch
PINCH_DEBOUNCE = 0.55   # seconds between pinch events

SPAWN_DUR      = 0.40   # spawn / despawn animation duration
HUE_SPEED      = 0.12   # colour-cycle speed (hue units/sec)

WINDOW = "✨ Magic Ball  –  Pinch to summon  |  Q to quit"

# Hand skeleton connections (MediaPipe)
_HAND_CONNS = [
    (0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),(0,17),
]
_TIPS = frozenset({4, 8, 12, 16, 20})


# ─────────────────────────────────────────────────────────────────────────────
# Colour helper
# ─────────────────────────────────────────────────────────────────────────────

def _hue_bgr(hue: float, sat: float = 0.90, val: float = 1.0) -> tuple[int, int, int]:
    """HSV → BGR tuple."""
    r, g, b = colorsys.hsv_to_rgb(hue % 1.0, sat, val)
    return (int(b * 255), int(g * 255), int(r * 255))


# ─────────────────────────────────────────────────────────────────────────────
# Particle
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Particle:
    x   : float
    y   : float
    vx  : float
    vy  : float
    life: float          # 1.0 = fresh, 0.0 = dead
    decay: float         # life lost per second
    hue : float
    size: int

    def update(self, dt: float) -> None:
        self.x    += self.vx * dt
        self.y    += self.vy * dt
        self.vx   *= 0.92
        self.vy   *= 0.92
        self.vy   += 80 * dt  # slight gravity
        self.life -= self.decay * dt

    @property
    def alive(self) -> bool:
        return self.life > 0.0


def _burst(
    particles: list[Particle],
    cx: float,
    cy: float,
    hue: float,
    count: int = 28,
    speed_range: tuple[float, float] = (120, 420),
) -> None:
    """Emit a burst of particles from (cx, cy)."""
    for _ in range(count):
        angle  = random.uniform(0, 2 * math.pi)
        speed  = random.uniform(*speed_range)
        vx     = math.cos(angle) * speed
        vy     = math.sin(angle) * speed
        life   = random.uniform(0.5, 1.0)
        decay  = random.uniform(1.2, 2.5)
        ph     = (hue + random.uniform(-0.15, 0.15)) % 1.0
        size   = random.randint(2, 7)
        particles.append(Particle(cx, cy, vx, vy, life, decay, ph, size))


# ─────────────────────────────────────────────────────────────────────────────
# Magic Ball
# ─────────────────────────────────────────────────────────────────────────────

class MagicBall:
    """
    A glowing sphere with spring-physics and 3-D rolling visuals.

    Physics overview
    ────────────────
    The ball is attracted to the palm centre by a spring force (Hooke's law).
    Velocity decays each frame (damping = friction).
    When no hand is visible, gravity pulls the ball downward.
    All boundaries bounce with energy loss (BOUNCE_DAMP).
    The rolling angle accumulates from linear speed → spinning equator lines.
    """

    def __init__(self, x: float, y: float) -> None:
        self.x    = float(x)
        self.y    = float(y)
        self.vx   = random.uniform(-60, 60)
        self.vy   = random.uniform(-80, 0)
        self.hue  = random.random()

        # Rolling rotation angles (drive the ellipse animation)
        self.roll_y = random.uniform(0, 2 * math.pi)   # equator spin
        self.roll_x = random.uniform(0, 2 * math.pi)   # meridian tilt

        self.spawn_t    = time.perf_counter()
        self.despawn_t  : Optional[float] = None   # set when dismissed

    # ── animated scale ────────────────────────────────────────────────────

    def _scale(self, now: float) -> float:
        if self.despawn_t is not None:
            age = now - self.despawn_t
            return max(0.0, 1.0 - age / SPAWN_DUR)
        age = now - self.spawn_t
        if age >= SPAWN_DUR:
            return 1.0
        t = age / SPAWN_DUR
        # Ease-out with gentle overshoot bounce
        return min(1.3, t + 0.30 * math.sin(t * math.pi))

    def radius(self, now: float) -> int:
        return max(1, int(BALL_RADIUS * self._scale(now)))

    # ── fully despawned? ─────────────────────────────────────────────────

    def is_dead(self, now: float) -> bool:
        return self.despawn_t is not None and (now - self.despawn_t) >= SPAWN_DUR

    # ── physics ──────────────────────────────────────────────────────────

    def update(
        self,
        palm: Optional[tuple[int, int]],
        fw: int,
        fh: int,
        dt: float,
        now: float,
    ) -> None:
        ax, ay = 0.0, 0.0

        if palm is not None:
            # Spring pull toward palm centre
            dx = palm[0] - self.x
            dy = palm[1] - self.y
            ax += SPRING_K * dx
            ay += SPRING_K * dy
        else:
            # Free fall when no hand detected
            ay += GRAVITY

        # Integrate velocity → damping → position
        self.vx = (self.vx + ax * dt) * DAMPING
        self.vy = (self.vy + ay * dt) * DAMPING

        self.x += self.vx * dt
        self.y += self.vy * dt

        # Rolling angle: linear speed → angular speed (v = ω × r)
        linear_speed = math.hypot(self.vx, self.vy)
        omega        = linear_speed / max(BALL_RADIUS, 1) * 0.55
        # Direction of movement determines which axis rolls
        if linear_speed > 1.0:
            mx = self.vx / linear_speed   # movement direction
            my = self.vy / linear_speed
            self.roll_y += omega * dt * mx
            self.roll_x += omega * dt * my

        # Wall bounces
        r = self.radius(now)
        if self.x - r < 0:
            self.x  = float(r)
            self.vx = abs(self.vx) * BOUNCE_DAMP
        if self.x + r > fw:
            self.x  = float(fw - r)
            self.vx = -abs(self.vx) * BOUNCE_DAMP
        if self.y - r < 0:
            self.y  = float(r)
            self.vy = abs(self.vy) * BOUNCE_DAMP
        if self.y + r > fh:
            self.y  = float(fh - r)
            self.vy = -abs(self.vy) * BOUNCE_DAMP

        # Slow hue shift
        self.hue = (self.hue + HUE_SPEED * dt) % 1.0

    # ── rendering ────────────────────────────────────────────────────────

    def draw(self, frame: np.ndarray, now: float) -> None:
        r = self.radius(now)
        if r < 2:
            return

        cx, cy    = int(self.x), int(self.y)
        col_main  = _hue_bgr(self.hue, 0.88, 1.00)
        col_inner = _hue_bgr(self.hue + 0.12, 0.70, 1.00)
        col_glow  = _hue_bgr(self.hue - 0.08, 0.60, 1.00)
        speed     = math.hypot(self.vx, self.vy)

        # ── Multi-layer outer glow ────────────────────────────────────────
        glow_layers = [
            (r * 3.8, 0.04),
            (r * 2.8, 0.08),
            (r * 2.0, 0.14),
            (r * 1.5, 0.20),
        ]
        for gr, ga in glow_layers:
            ir = max(1, int(gr))
            ov = frame.copy()
            cv2.circle(ov, (cx, cy), ir, col_glow, -1)
            cv2.addWeighted(ov, ga, frame, 1 - ga, 0, frame)

        # ── Speed motion glow (brighter when moving fast) ─────────────────
        if speed > 200:
            trail_alpha = min(0.45, speed / 1800)
            ov_t = frame.copy()
            trail_r = r + int(speed / 100)
            cv2.circle(ov_t, (cx, cy), trail_r, col_main, 3, cv2.LINE_AA)
            cv2.addWeighted(ov_t, trail_alpha, frame, 1 - trail_alpha, 0, frame)

        # ── Main filled sphere ────────────────────────────────────────────
        cv2.circle(frame, (cx, cy), r, col_main, -1, cv2.LINE_AA)

        # ── Inner shadow (darker bottom-right → illusion of depth) ────────
        shadow_col = tuple(max(0, int(c * 0.28)) for c in col_main)
        ov_sh = frame.copy()
        cv2.circle(ov_sh, (cx + r // 4, cy + r // 4), int(r * 0.78),
                   shadow_col, -1, cv2.LINE_AA)
        cv2.addWeighted(ov_sh, 0.55, frame, 0.45, 0, frame)

        # ── 3-D wireframe lines (equator + meridian, spinning) ────────────
        # Equator: horizontal ellipse whose y-radius oscillates with roll_y
        eq_ry = max(1, int(r * abs(math.cos(self.roll_y)) * 0.38))
        cv2.ellipse(frame, (cx, cy), (r, eq_ry),
                    0, 0, 360, col_inner, 1, cv2.LINE_AA)

        # Meridian: vertical ellipse whose x-radius oscillates with roll_x
        mer_rx = max(1, int(r * abs(math.cos(self.roll_x)) * 0.38))
        cv2.ellipse(frame, (cx, cy), (mer_rx, r),
                    0, 0, 360, col_inner, 1, cv2.LINE_AA)

        # Diagonal great circle for extra depth
        diag_r = max(1, int(r * abs(math.sin(self.roll_y + 0.6)) * 0.38))
        cv2.ellipse(frame, (cx, cy), (r, diag_r),
                    45, 0, 360, col_inner, 1, cv2.LINE_AA)

        # ── Specular highlight (white blob, top-left) ─────────────────────
        hlx = cx - r // 3
        hly = cy - r // 3
        hlr = max(2, r // 3)
        cv2.circle(frame, (hlx, hly), hlr, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(frame, (hlx - hlr // 3, hly - hlr // 3),
                   max(1, hlr // 2), (255, 255, 255), -1, cv2.LINE_AA)

        # ── Speed readout (subtle) ─────────────────────────────────────────
        if speed > 80:
            spd_txt = f"{int(speed)} px/s"
            cv2.putText(frame, spd_txt, (cx - 25, cy + r + 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, col_inner, 1, cv2.LINE_AA)


# ─────────────────────────────────────────────────────────────────────────────
# Gesture helpers  (self-contained)
# ─────────────────────────────────────────────────────────────────────────────

def _hand_scale(hand: DetectedHand, fw: int, fh: int) -> float:
    if len(hand.landmarks) < 10:
        return 1.0
    p0 = landmark_to_pixel(hand.landmarks[0], fw, fh)
    p9 = landmark_to_pixel(hand.landmarks[9], fw, fh)
    return max(math.hypot(p0[0]-p9[0], p0[1]-p9[1]), 1.0)


def _palm_center(hand: DetectedHand, fw: int, fh: int) -> tuple[int, int]:
    pts = [landmark_to_pixel(hand.landmarks[i], fw, fh)
           for i in (0, 5, 9, 13, 17) if i < len(hand.landmarks)]
    if not pts:
        return (0, 0)
    return (int(sum(p[0] for p in pts) / len(pts)),
            int(sum(p[1] for p in pts) / len(pts)))


def _is_pinch(hand: DetectedHand, fw: int, fh: int) -> bool:
    if len(hand.landmarks) < 9:
        return False
    t4 = landmark_to_pixel(hand.landmarks[4], fw, fh)
    t8 = landmark_to_pixel(hand.landmarks[8], fw, fh)
    return math.hypot(t4[0]-t8[0], t4[1]-t8[1]) < _hand_scale(hand, fw, fh) * PINCH_RATIO


def _index_tip(hand: DetectedHand, fw: int, fh: int) -> tuple[int, int]:
    return landmark_to_pixel(hand.landmarks[8], fw, fh)


# ─────────────────────────────────────────────────────────────────────────────
# Skeleton drawing (subtle)
# ─────────────────────────────────────────────────────────────────────────────

def _draw_skeleton(
    frame: np.ndarray,
    hand: DetectedHand,
    fw: int, fh: int,
    pinching: bool,
) -> None:
    col = (100, 200, 70) if hand.label == "Left" else (70, 110, 210)
    if pinching:
        col = (200, 200, 255)   # brighten when pinching

    for s, e in _HAND_CONNS:
        if s < len(hand.landmarks) and e < len(hand.landmarks):
            p1 = landmark_to_pixel(hand.landmarks[s], fw, fh)
            p2 = landmark_to_pixel(hand.landmarks[e], fw, fh)
            cv2.line(frame, p1, p2, col, 1, cv2.LINE_AA)

    for idx, lm in enumerate(hand.landmarks):
        p = landmark_to_pixel(lm, fw, fh)
        r = 5 if idx in _TIPS else 2
        cv2.circle(frame, p, r, col, -1, cv2.LINE_AA)


# ─────────────────────────────────────────────────────────────────────────────
# HUD
# ─────────────────────────────────────────────────────────────────────────────

def _draw_hud(
    frame: np.ndarray,
    fps: float,
    hand_count: int,
    ball: Optional[MagicBall],
    now: float,
) -> None:
    m  = 10
    pw = 270
    ph = 110 if ball else 125

    bg = frame.copy()
    cv2.rectangle(bg, (m, m), (m+pw, m+ph), (10, 10, 10), -1)
    cv2.addWeighted(bg, 0.70, frame, 0.30, 0, frame)

    font = cv2.FONT_HERSHEY_SIMPLEX
    x0, y0, lh = m+8, m+20, 21

    def put(t, row, col=(210,210,210), sc=0.50):
        cv2.putText(frame, t, (x0, y0+row*lh), font, sc, col, 1, cv2.LINE_AA)

    put(f"FPS: {fps:4.1f}   Hands: {hand_count}", 0, (80,220,80))

    if ball is None:
        put("No ball  —  pinch to summon ✨", 1, (200,200,100))
    else:
        speed = math.hypot(ball.vx, ball.vy)
        put(f"Ball speed: {int(speed):4d} px/s", 1, _hue_bgr(ball.hue))

    put("────────────────────────────", 2, (55,55,55), 0.38)
    put("Pinch  →  summon / dismiss", 3, (130,130,130), 0.42)
    put("Move hand fast  →  throw!", 4, (130,130,130), 0.42)
    if ball is None:
        put("Let your palm go flat  →  catch", 5, (130,130,130), 0.42)

    # Pinch hint on first launch
    if ball is None and hand_count == 0:
        h, w = frame.shape[:2]
        hint = "Show your hand and PINCH to summon the ball"
        (tw, _), _ = cv2.getTextSize(hint, font, 0.65, 1)
        tx = (w - tw) // 2
        ty = h // 2
        bg2 = frame.copy()
        cv2.rectangle(bg2, (tx-12, ty-20), (tx+tw+12, ty+8), (10,10,10), -1)
        cv2.addWeighted(bg2, 0.6, frame, 0.4, 0, frame)
        cv2.putText(frame, hint, (tx, ty), font, 0.65, (200,220,255), 1, cv2.LINE_AA)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    print()
    print("=" * 55)
    print("  ✨  Magic Ball  –  hand-gesture-canvas")
    print("=" * 55)
    print("  PINCH (thumb ↔ index)  →  summon the ball")
    print("  The ball rolls on your palm with spring physics.")
    print("  Flick your hand fast  →  throw the ball!")
    print("  Pinch again            →  dismiss")
    print("  Q / ESC                →  quit")
    print("=" * 55)
    print()

    # ── camera ──────────────────────────────────────────────────────────────
    backends = (
        [(cv2.CAP_AVFOUNDATION, "AVFoundation")] if platform.system() == "Darwin" else []
    ) + [(cv2.CAP_ANY, "Default")]

    cap: Optional[cv2.VideoCapture] = None
    for backend, name in backends:
        c = cv2.VideoCapture(CAMERA_INDEX, backend)
        if c.isOpened():
            c.set(cv2.CAP_PROP_FRAME_WIDTH,  PREF_W)
            c.set(cv2.CAP_PROP_FRAME_HEIGHT, PREF_H)
            cap = c
            print(f"[ball] Camera opened ({name})")
            break
        c.release()

    if cap is None or not cap.isOpened():
        print("[ball] ERROR: Cannot open camera.")
        print("   → System Settings → Privacy & Security → Camera")
        sys.exit(1)

    fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[ball] Frame size: {fw}×{fh}")

    tracker  = HandTracker()
    ball     : Optional[MagicBall]  = None
    particles: list[Particle]       = []

    fps_hist    : deque[float] = deque(maxlen=30)
    t_start     = time.perf_counter()
    t_prev      = t_start
    last_pinch  = 0.0   # debounce timestamp

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, fw, fh)

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                time.sleep(0.01)
                continue

            frame  = cv2.flip(frame, 1)
            now    = time.perf_counter()
            ts_ms  = int((now - t_start) * 1000)
            dt     = max(now - t_prev, 1e-4)
            t_prev = now

            fps_hist.append(1.0 / dt)
            fps = sum(fps_hist) / len(fps_hist)

            # ── detect hands ──────────────────────────────────────────────
            hands  = tracker.detect(frame, ts_ms)
            hbl    = {h.label: h for h in hands}

            # Pick the "primary" hand for ball interaction
            # Prefer whichever hand the ball is closest to
            primary_hand: Optional[DetectedHand] = None
            if hbl:
                if len(hbl) == 1:
                    primary_hand = next(iter(hbl.values()))
                elif ball is not None:
                    # Use the hand whose palm is closest to the ball
                    best_d, best_h = float("inf"), None
                    for h in hbl.values():
                        pc = _palm_center(h, fw, fh)
                        d  = math.hypot(pc[0]-ball.x, pc[1]-ball.y)
                        if d < best_d:
                            best_d, best_h = d, h
                    primary_hand = best_h
                else:
                    # No ball: use first hand for pinch
                    primary_hand = next(iter(hbl.values()))

            # ── draw skeletons ────────────────────────────────────────────
            for label, hand in hbl.items():
                pinching = _is_pinch(hand, fw, fh)
                _draw_skeleton(frame, hand, fw, fh, pinching)

                # Pinch indicator: glow ring at fingertip
                if pinching:
                    tip  = _index_tip(hand, fw, fh)
                    t4   = landmark_to_pixel(hand.landmarks[4], fw, fh)
                    midx = (tip[0]+t4[0])//2
                    midy = (tip[1]+t4[1])//2
                    ov_p = frame.copy()
                    cv2.circle(ov_p, (midx, midy), 18,
                               (180, 120, 255), -1, cv2.LINE_AA)
                    cv2.addWeighted(ov_p, 0.45, frame, 0.55, 0, frame)
                    cv2.circle(frame, (midx, midy), 18,
                               (255, 200, 255), 2, cv2.LINE_AA)

            # ── pinch detection → summon / dismiss ────────────────────────
            if primary_hand and _is_pinch(primary_hand, fw, fh):
                if now - last_pinch > PINCH_DEBOUNCE:
                    last_pinch = now
                    if ball is None or ball.is_dead(now):
                        # SUMMON
                        tip = _index_tip(primary_hand, fw, fh)
                        ball = MagicBall(float(tip[0]), float(tip[1]))
                        _burst(particles, tip[0], tip[1],
                               ball.hue, count=32, speed_range=(100, 380))
                        print("[ball] Summoned ✨")
                    elif ball.despawn_t is None:
                        # DISMISS
                        _burst(particles, ball.x, ball.y,
                               ball.hue, count=40, speed_range=(80, 500))
                        ball.despawn_t = now
                        print("[ball] Dismissed.")

            # ── ball physics ──────────────────────────────────────────────
            palm_pt: Optional[tuple[int, int]] = None
            if primary_hand is not None:
                palm_pt = _palm_center(primary_hand, fw, fh)

            if ball is not None:
                if ball.is_dead(now):
                    ball = None
                else:
                    ball.update(palm_pt, fw, fh, dt, now)

            # ── draw ball ─────────────────────────────────────────────────
            if ball is not None:
                ball.draw(frame, now)

            # ── update & draw particles ───────────────────────────────────
            alive: list[Particle] = []
            for p in particles:
                p.update(dt)
                if p.alive:
                    alive.append(p)
                    alpha = p.life
                    col   = _hue_bgr(p.hue, 0.9, 1.0)
                    cv2.circle(frame, (int(p.x), int(p.y)),
                               max(1, int(p.size * alpha)), col,
                               -1, cv2.LINE_AA)
            particles = alive

            # ── palm indicator (subtle target ring) ───────────────────────
            if palm_pt and ball is not None:
                dist_to_ball = math.hypot(palm_pt[0]-ball.x, palm_pt[1]-ball.y)
                if dist_to_ball > 40:
                    ring_alpha = min(0.35, dist_to_ball / 500)
                    ov_r = frame.copy()
                    cv2.circle(ov_r, palm_pt, 22,
                               _hue_bgr(ball.hue, 0.5, 1.0), 2, cv2.LINE_AA)
                    cv2.addWeighted(ov_r, ring_alpha, frame, 1-ring_alpha, 0, frame)

            # ── HUD ───────────────────────────────────────────────────────
            _draw_hud(frame, fps, len(hbl), ball, now)

            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break

    except KeyboardInterrupt:
        print("\n[ball] Interrupted.")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        tracker.close()
        print("[ball] Done.")


if __name__ == "__main__":
    main()
