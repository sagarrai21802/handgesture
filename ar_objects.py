"""
ar_objects.py  –  AR Object Manipulation via Hand Gestures
===========================================================
Standalone module inside hand-gesture-canvas/.
Reuses hand_tracker.py from the same folder; everything else is self-contained.

Features
--------
• 3-D wireframe cubes and spheres rendered on the live camera feed.
• Fist gesture  →  grab and move an object in X-Y.
• Two fists on the same object  →  rotate (inter-hand angle → Y-axis)
  and scale (inter-hand distance).
• Pinch gesture  →  spawn a new random object at the index fingertip.
• Idle rotation: objects auto-spin slowly when no one holds them.
• Depth shading: closer edges brighter, farther edges dimmer.
• Spawn animation: objects grow from zero with a satisfying ease-out.

Run
---
    source .venv/bin/activate
    python ar_objects.py

Controls
--------
    Fist (close to object)         Grab & drag
    Two fists on the same object   Rotate + scale
    Pinch                          Spawn new object at fingertip
    SPACE                          Spawn cube at screen centre
    V                              Spawn sphere at screen centre
    C                              Clear all objects
    Q / ESC                        Quit
"""

from __future__ import annotations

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

# Reuse the MediaPipe hand tracker from the same project directory
_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE))
from hand_tracker import HandTracker, DetectedHand, landmark_to_pixel   # noqa: E402

# ─────────────────────────────────────────────────────────────────────────────
# App constants
# ─────────────────────────────────────────────────────────────────────────────

CAMERA_INDEX    = 0
PREF_W          = 1280
PREF_H          = 720

FOCAL_LENGTH    = 750.0     # perspective projection focal length (pixels)
GRAB_RADIUS     = 95        # px: fist must be this close to the object centre
FIST_RATIO      = 0.52      # fingertip-to-palm / hand_scale threshold for fist
PINCH_RATIO     = 0.35      # thumb-index / hand_scale threshold for pinch
MAX_OBJECTS     = 10        # hard cap on scene objects
SPAWN_DURATION  = 0.45      # seconds for the spawn scale-in animation
IDLE_SPIN_BASE  = 0.40      # rad/s baseline idle rotation speed

OBJECT_COLORS: list[tuple[int, int, int]] = [   # BGR
    (255, 200,  50),   # bright cyan
    (180,  50, 255),   # magenta
    ( 50, 220, 255),   # yellow
    ( 50, 255, 130),   # green
    (255,  80,  50),   # blue
    (  0, 170, 255),   # orange
    (255,  50, 180),   # violet-blue
    (100, 255, 200),   # mint
]

WINDOW = "AR Objects  |  Q/ESC = quit"

# Hand skeleton connections (MediaPipe)
_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),
    (0,17),
]
_TIPS = frozenset({4, 8, 12, 16, 20})


# ─────────────────────────────────────────────────────────────────────────────
# 3-D math utilities
# ─────────────────────────────────────────────────────────────────────────────

def _rx(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1,0,0],[0,c,-s],[0,s,c]], dtype=np.float64)

def _ry(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c,0,s],[0,1,0],[-s,0,c]], dtype=np.float64)

def _rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c,-s,0],[s,c,0],[0,0,1]], dtype=np.float64)

def rotation_matrix(rx: float, ry: float, rz: float) -> np.ndarray:
    """Combined rotation matrix R = Rz @ Rx @ Ry."""
    return _rz(rz) @ _rx(rx) @ _ry(ry)

def perspective_project(
    pts: np.ndarray,        # (N, 3) world-space points
    cx: float,
    cy: float,
    focal: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Simple perspective projection.

    Returns
    -------
    pts_2d : (N, 2) int array of screen coordinates
    depths : (N,)  float array of local z values (for depth shading)
    """
    z = pts[:, 2] + focal               # shift so z=0 objects project 1:1
    z = np.maximum(z, 1.0)             # clamp: nothing behind camera
    s = focal / z                       # perspective scale per point
    xs = cx + pts[:, 0] * s
    ys = cy + pts[:, 1] * s
    return np.stack([xs, ys], axis=1).astype(np.int32), pts[:, 2].copy()


# ─────────────────────────────────────────────────────────────────────────────
# Wireframe shape factories  (unit-scale, centred at origin)
# ─────────────────────────────────────────────────────────────────────────────

def _make_cube() -> tuple[np.ndarray, list[tuple[int, int]]]:
    """8 vertices, 12 edges – a unit cube."""
    verts = np.array([
        [-0.5, -0.5, -0.5], [ 0.5, -0.5, -0.5],
        [-0.5,  0.5, -0.5], [ 0.5,  0.5, -0.5],
        [-0.5, -0.5,  0.5], [ 0.5, -0.5,  0.5],
        [-0.5,  0.5,  0.5], [ 0.5,  0.5,  0.5],
    ], dtype=np.float64)
    edges = [
        (0,1),(1,3),(3,2),(2,0),   # front face
        (4,5),(5,7),(7,6),(6,4),   # back face
        (0,4),(1,5),(2,6),(3,7),   # connecting pillars
    ]
    return verts, edges


def _make_sphere(n_lat: int = 8, n_lon: int = 12) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Latitude/longitude wireframe of a unit sphere."""
    verts: list[list[float]] = []
    for i in range(n_lat):
        theta = (i / (n_lat - 1) - 0.5) * math.pi   # -π/2 … +π/2
        y = math.sin(theta)
        r = math.cos(theta)
        for j in range(n_lon):
            phi = j / n_lon * 2 * math.pi
            verts.append([r * math.cos(phi), y, r * math.sin(phi)])

    v = np.array(verts, dtype=np.float64)

    def vidx(lat_i: int, lon_j: int) -> int:
        return lat_i * n_lon + lon_j % n_lon

    edges: list[tuple[int, int]] = []
    for i in range(n_lat):           # latitude rings
        for j in range(n_lon):
            edges.append((vidx(i, j), vidx(i, j + 1)))
    for j in range(n_lon):           # longitude arcs
        for i in range(n_lat - 1):
            edges.append((vidx(i, j), vidx(i + 1, j)))

    return v, edges


# ─────────────────────────────────────────────────────────────────────────────
# 3-D object dataclass
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ARObject:
    """A 3-D wireframe object in world space."""

    vertices_local : np.ndarray            # (N, 3) unit-shape vertices
    edges          : list[tuple[int, int]]
    pos            : np.ndarray            # [x, y, z]  (world pixels for x/y, depth for z)
    rot            : np.ndarray            # [rx, ry, rz] euler angles (radians)
    scale          : float                 # world units (≈ visual px at z=0)
    color          : tuple[int, int, int]  # BGR
    shape_name     : str                   # "cube" | "sphere"
    spawn_time     : float = field(default_factory=time.perf_counter)
    idle_spin      : float = IDLE_SPIN_BASE
    grabbed        : bool  = False
    grab_label     : Optional[str] = None  # "Left" | "Right" | None

    # ---------------------------------------------------------------- helpers

    def effective_scale(self, now: float) -> float:
        """Animated scale during spawn; full scale afterwards."""
        age = now - self.spawn_time
        if age >= SPAWN_DURATION:
            return self.scale
        t = age / SPAWN_DURATION
        # Ease-out with a slight overshoot bounce
        ease = 1.0 + 0.18 * math.sin(t * math.pi)
        return self.scale * t * ease

    def world_vertices(self, now: float) -> np.ndarray:
        """Rotate → scale → translate into world space."""
        R = rotation_matrix(*self.rot.tolist())
        s = self.effective_scale(now)
        return (self.vertices_local @ R.T) * s + self.pos   # (N, 3)

    def screen_center(self, cx: float, cy: float, focal: float, now: float) -> tuple[int, int]:
        """Project the object centre to screen pixels."""
        z  = self.pos[2] + focal
        z  = max(z, 1.0)
        sc = focal / z
        return (int(cx + self.pos[0] * sc), int(cy + self.pos[1] * sc))

    def spin(self, dt: float) -> None:
        """Idle rotation around Y-axis."""
        if not self.grabbed:
            self.rot[1] = (self.rot[1] + self.idle_spin * dt) % (2 * math.pi)


# ─────────────────────────────────────────────────────────────────────────────
# Gesture helpers  (self-contained, no config.py dependency)
# ─────────────────────────────────────────────────────────────────────────────

def _hand_scale(hand: DetectedHand, fw: int, fh: int) -> float:
    """Wrist (0) → middle-MCP (9) distance in pixels."""
    if len(hand.landmarks) < 10:
        return 1.0
    p0 = landmark_to_pixel(hand.landmarks[0], fw, fh)
    p9 = landmark_to_pixel(hand.landmarks[9], fw, fh)
    return max(math.hypot(p0[0]-p9[0], p0[1]-p9[1]), 1.0)


def _palm_center(hand: DetectedHand, fw: int, fh: int) -> tuple[int, int]:
    """Mean pixel position of palm base landmarks {0, 5, 9, 13, 17}."""
    idxs = [i for i in (0, 5, 9, 13, 17) if i < len(hand.landmarks)]
    if not idxs:
        return (0, 0)
    pts = [landmark_to_pixel(hand.landmarks[i], fw, fh) for i in idxs]
    return (int(sum(p[0] for p in pts) / len(pts)),
            int(sum(p[1] for p in pts) / len(pts)))


def _is_fist(hand: DetectedHand, fw: int, fh: int) -> bool:
    """All four non-thumb fingertips within FIST_RATIO * hand_scale of palm."""
    if len(hand.landmarks) < 21:
        return False
    palm = _palm_center(hand, fw, fh)
    scale = _hand_scale(hand, fw, fh)
    for i in (8, 12, 16, 20):
        tip = landmark_to_pixel(hand.landmarks[i], fw, fh)
        if math.hypot(tip[0]-palm[0], tip[1]-palm[1]) > scale * FIST_RATIO:
            return False
    return True


def _is_pinch(hand: DetectedHand, fw: int, fh: int) -> bool:
    """Thumb tip (4) within PINCH_RATIO * hand_scale of index tip (8)."""
    if len(hand.landmarks) < 9:
        return False
    t4 = landmark_to_pixel(hand.landmarks[4], fw, fh)
    t8 = landmark_to_pixel(hand.landmarks[8], fw, fh)
    return math.hypot(t4[0]-t8[0], t4[1]-t8[1]) < _hand_scale(hand, fw, fh) * PINCH_RATIO


def _index_tip(hand: DetectedHand, fw: int, fh: int) -> tuple[int, int]:
    return landmark_to_pixel(hand.landmarks[8], fw, fh)


# ─────────────────────────────────────────────────────────────────────────────
# AR Scene
# ─────────────────────────────────────────────────────────────────────────────

class ARScene:
    """
    Manages the list of ARObjects and all hand-interaction logic.

    Interaction priority
    --------------------
    1. Both hands in fist AND both within grab radius of the same object
       → two-hand rotate + scale.
    2. Single fist near object → grab + translate.
    3. Pinch (not fist) → spawn new object.
    """

    def __init__(self, fw: int, fh: int) -> None:
        self.fw  = fw
        self.fh  = fh
        self.cx  = fw / 2.0
        self.cy  = fh / 2.0

        self.objects: list[ARObject] = []

        # Per-hand state
        self._prev_palm  : dict[str, tuple[int, int]] = {}
        self._prev_angle : Optional[float] = None   # two-hand rotation tracking
        self._prev_dist  : Optional[float] = None   # two-hand scale tracking
        self._last_pinch : dict[str, float] = {"Left": 0.0, "Right": 0.0}
        self._pinch_cd   = 0.55   # seconds between spawns

        # Start with two objects so the user has something to play with
        self.spawn("cube",   wx=-200)
        self.spawn("sphere", wx= 200)

    # ─────────────────────────────────────────────── spawn ──────────────────

    def spawn(
        self,
        shape: str = "cube",
        wx: float = 0.0,
        wy: float = 0.0,
        wz: float = 0.0,
    ) -> ARObject:
        """Add a new wireframe object to the scene."""
        if len(self.objects) >= MAX_OBJECTS:
            # Replace the oldest object instead of ignoring
            self.objects.pop(0)

        verts, edges = _make_cube() if shape == "cube" else _make_sphere()
        obj = ARObject(
            vertices_local=verts,
            edges=edges,
            pos=np.array([wx, wy, wz], dtype=np.float64),
            rot=np.array([
                random.uniform(-0.3, 0.3),
                random.uniform(0.0, 2 * math.pi),
                0.0,
            ]),
            scale=random.uniform(95, 145),
            color=random.choice(OBJECT_COLORS),
            shape_name=shape,
            idle_spin=random.choice([-1, 1]) * random.uniform(0.25, 0.65),
        )
        self.objects.append(obj)
        return obj

    # ─────────────────────────────────────────────── update ─────────────────

    def update(
        self,
        hands_by_label: dict[str, DetectedHand],
        now: float,
        dt: float,
    ) -> None:
        fw, fh = self.fw, self.fh
        cx, cy = self.cx, self.cy

        # ── collect per-hand gesture states ──────────────────────────────────
        fist_map   : dict[str, bool]             = {}
        pinch_map  : dict[str, bool]             = {}
        palm_map   : dict[str, tuple[int, int]]  = {}

        for label, hand in hands_by_label.items():
            fist_map[label]  = _is_fist(hand, fw, fh)
            pinch_map[label] = _is_pinch(hand, fw, fh)
            palm_map[label]  = _palm_center(hand, fw, fh)

        # ── release objects whose hand has disappeared ────────────────────────
        for obj in self.objects:
            if obj.grab_label and obj.grab_label not in hands_by_label:
                obj.grabbed    = False
                obj.grab_label = None

        # ── pinch → spawn ────────────────────────────────────────────────────
        for label, hand in hands_by_label.items():
            if pinch_map[label] and not fist_map[label]:
                if now - self._last_pinch.get(label, 0) > self._pinch_cd:
                    self._last_pinch[label] = now
                    tip = _index_tip(hand, fw, fh)
                    shape = random.choice(["cube", "sphere"])
                    # Convert screen tip to world at z = 0
                    self.spawn(shape, wx=tip[0] - cx, wy=tip[1] - cy, wz=0.0)

        # ── single-hand fist → grab / translate ──────────────────────────────
        for label in ("Left", "Right"):
            if label not in hands_by_label:
                self._prev_palm.pop(label, None)
                continue

            hand    = hands_by_label[label]
            is_fist = fist_map[label]
            p       = palm_map[label]

            if is_fist:
                # Already grabbing?
                grabbed_obj = next((o for o in self.objects if o.grab_label == label), None)

                if grabbed_obj is None:
                    # Try to grab the nearest object within GRAB_RADIUS
                    closest, closest_dist = None, float("inf")
                    for obj in self.objects:
                        if obj.grab_label is not None:
                            continue   # already grabbed by other hand
                        sc = obj.screen_center(cx, cy, FOCAL_LENGTH, now)
                        d  = math.hypot(p[0]-sc[0], p[1]-sc[1])
                        if d < GRAB_RADIUS and d < closest_dist:
                            closest, closest_dist = obj, d
                    if closest is not None:
                        closest.grabbed    = True
                        closest.grab_label = label
                        grabbed_obj        = closest

                if grabbed_obj is not None:
                    prev = self._prev_palm.get(label)
                    if prev is not None:
                        dx, dy = p[0] - prev[0], p[1] - prev[1]
                        # Unproject pixel delta back to world delta at obj depth
                        z_eff = grabbed_obj.pos[2] + FOCAL_LENGTH
                        w     = FOCAL_LENGTH / max(z_eff, 1.0)
                        grabbed_obj.pos[0] += dx / w
                        grabbed_obj.pos[1] += dy / w
            else:
                # Release any object this hand was holding
                for obj in self.objects:
                    if obj.grab_label == label:
                        obj.grabbed    = False
                        obj.grab_label = None

            self._prev_palm[label] = p

        # ── two-hand fist → rotate + scale ──────────────────────────────────
        if (
            len(hands_by_label) == 2
            and fist_map.get("Left")
            and fist_map.get("Right")
        ):
            lp = palm_map["Left"]
            rp = palm_map["Right"]

            # Find an object held by either hand (prefer one that's held)
            two_obj: Optional[ARObject] = None
            for obj in self.objects:
                if obj.grab_label in ("Left", "Right"):
                    two_obj = obj
                    break

            if two_obj is not None:
                dx        = rp[0] - lp[0]
                dy        = rp[1] - lp[1]
                cur_angle = math.atan2(dy, dx)
                cur_dist  = math.hypot(dx, dy)

                if self._prev_angle is not None and self._prev_dist is not None:
                    da = cur_angle - self._prev_angle
                    # Wrap to [-π, π]
                    if da >  math.pi: da -= 2 * math.pi
                    if da < -math.pi: da += 2 * math.pi

                    # Y-axis rotation from horizontal hand angle
                    two_obj.rot[1] += da * 2.5

                    # X-axis tilt from vertical hand spread
                    two_obj.rot[0] += (dy - (self._prev_palm.get("Right",(0,0))[1]
                                             - self._prev_palm.get("Left",(0,0))[1])) * 0.003

                    # Scale from distance change
                    if self._prev_dist > 1.0:
                        ratio          = cur_dist / self._prev_dist
                        two_obj.scale  = max(40.0, min(280.0, two_obj.scale * ratio))

                self._prev_angle = cur_angle
                self._prev_dist  = cur_dist
            else:
                self._prev_angle = self._prev_dist = None
        else:
            self._prev_angle = self._prev_dist = None

        # ── idle spin ────────────────────────────────────────────────────────
        for obj in self.objects:
            obj.spin(dt)

    # ─────────────────────────────────────────────── draw ───────────────────

    def draw(self, frame: np.ndarray, now: float) -> None:
        """Render all 3-D objects onto the frame."""
        overlay = frame.copy()
        # Draw farthest objects first (painter's algorithm by z)
        sorted_objs = sorted(self.objects, key=lambda o: -o.pos[2])
        for obj in sorted_objs:
            self._draw_object(overlay, obj, now)
        # Blend with slight transparency so camera feed shows through
        cv2.addWeighted(overlay, 0.93, frame, 0.07, 0, frame)

    def _draw_object(self, overlay: np.ndarray, obj: ARObject, now: float) -> None:
        cx, cy = self.cx, self.cy
        wv      = obj.world_vertices(now)                          # (N,3)
        pts2d, depths = perspective_project(wv, cx, cy, FOCAL_LENGTH)

        d_min  = depths.min()
        d_max  = depths.max()
        d_span = max(d_max - d_min, 1.0)

        pulse  = (math.sin(now * 7.0) + 1.0) / 2.0 if obj.grabbed else 0.0
        color  = obj.color

        sc = obj.screen_center(cx, cy, FOCAL_LENGTH, now)

        # ── grab aura ──
        if obj.grabbed:
            aura_r = int(obj.effective_scale(now) * 0.80 + pulse * 18)
            av = tuple(min(255, int(c * (0.35 + 0.65 * pulse))) for c in color)
            cv2.circle(overlay, sc, aura_r, av, 2, cv2.LINE_AA)
            cv2.circle(overlay, sc, aura_r + 8, av, 1, cv2.LINE_AA)

        # ── label ──
        lbl = ("✊ " if obj.grabbed else "") + obj.shape_name.upper()
        label_y = sc[1] - int(obj.effective_scale(now) * 0.85) - 6
        cv2.putText(overlay, lbl, (sc[0] - 20, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

        # ── edges ──
        for i, j in obj.edges:
            if i >= len(pts2d) or j >= len(pts2d):
                continue
            # Skip edges behind camera
            if wv[i, 2] + FOCAL_LENGTH < 5 or wv[j, 2] + FOCAL_LENGTH < 5:
                continue

            p1 = (int(pts2d[i, 0]), int(pts2d[i, 1]))
            p2 = (int(pts2d[j, 0]), int(pts2d[j, 1]))

            # Depth shading: 0 = closest, 1 = farthest
            z_mid   = ((depths[i] + depths[j]) / 2.0 - d_min) / d_span
            bright  = 1.0 - z_mid * 0.68 + pulse * 0.32
            bright  = max(0.15, min(1.0, bright))

            edge_color = tuple(min(255, int(c * bright + pulse * 50)) for c in color)
            thickness  = max(1, int(2.5 - z_mid * 1.2 + pulse * 1.5))

            # Soft glow base
            glow_c = tuple(min(255, int(c * 0.40 * bright)) for c in color)
            cv2.line(overlay, p1, p2, glow_c, thickness + 5, cv2.LINE_AA)
            # Sharp bright line on top
            cv2.line(overlay, p1, p2, edge_color, thickness, cv2.LINE_AA)

    # ─────────────────────────────────────────────── HUD ────────────────────

    def draw_hud(
        self,
        frame: np.ndarray,
        fps: float,
        hands_by_label: dict[str, DetectedHand],
        fist_map: dict[str, bool],
        pinch_map: dict[str, bool],
    ) -> None:
        """Semi-transparent info panel."""
        m = 10
        panel_w, panel_h = 295, 185

        bg = frame.copy()
        cv2.rectangle(bg, (m, m), (m + panel_w, m + panel_h), (12, 12, 12), -1)
        cv2.addWeighted(bg, 0.72, frame, 0.28, 0, frame)

        font   = cv2.FONT_HERSHEY_SIMPLEX
        x0, y0, lh = m + 8, m + 21, 22

        def put(txt: str, row: int, col=(210,210,210), sc=0.50) -> None:
            cv2.putText(frame, txt, (x0, y0 + row * lh), font, sc, col, 1, cv2.LINE_AA)

        put(f"FPS {fps:4.1f}   Objects: {len(self.objects)}/{MAX_OBJECTS}", 0, (80,220,80))
        put(f"Hands detected: {len(hands_by_label)}", 1)

        for i, label in enumerate(("Left", "Right")):
            if label in hands_by_label:
                f = fist_map.get(label, False)
                p = pinch_map.get(label, False)
                gesture = "FIST  grab/rotate" if f else ("PINCH  spawn" if p else "OPEN")
                col = (255,170,50) if f else ((160,60,255) if p else (160,160,160))
                put(f"{label}: {gesture}", 2 + i, col)
            else:
                put(f"{label}: --", 2 + i, (80,80,80))

        put("─────────────────────────────", 4, (55,55,55), 0.38)
        put("Fist→grab   2 fists→rotate+scale", 5, (125,125,125), 0.40)
        put("Pinch→spawn  SPACE→cube  V→sphere", 6, (125,125,125), 0.40)
        put("C→clear   Q/ESC→quit", 7, (125,125,125), 0.40)


# ─────────────────────────────────────────────────────────────────────────────
# Skeleton drawing (subtle, so it doesn't obscure the 3-D objects)
# ─────────────────────────────────────────────────────────────────────────────

def _draw_skeleton(
    frame: np.ndarray,
    hand: DetectedHand,
    fw: int, fh: int,
    is_fist: bool,
    is_pinch: bool,
) -> None:
    color = (130, 220, 90) if hand.label == "Left" else (90, 130, 230)
    # Dim skeleton further when fist is formed to highlight the grab state
    if is_fist:
        color = tuple(min(255, int(c * 1.4)) for c in color)

    for s, e in _CONNECTIONS:
        if s < len(hand.landmarks) and e < len(hand.landmarks):
            p1 = landmark_to_pixel(hand.landmarks[s], fw, fh)
            p2 = landmark_to_pixel(hand.landmarks[e], fw, fh)
            cv2.line(frame, p1, p2, color, 1, cv2.LINE_AA)

    for idx, lm in enumerate(hand.landmarks):
        p = landmark_to_pixel(lm, fw, fh)
        r = 5 if idx in _TIPS else 2
        cv2.circle(frame, p, r, color, -1, cv2.LINE_AA)

    # Draw palm-centre indicator
    pc = _palm_center(hand, fw, fh)
    ring_color = (0, 255, 100) if is_fist else (0, 180, 255)
    ring_r = 14 if is_fist else 8
    cv2.circle(frame, pc, ring_r, ring_color, 2, cv2.LINE_AA)
    if is_fist:
        cv2.putText(frame, "FIST", (pc[0]-15, pc[1]-18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, ring_color, 1, cv2.LINE_AA)


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    print()
    print("=" * 58)
    print("  AR Object Manipulation  –  hand-gesture-canvas")
    print("=" * 58)
    print("  Make a FIST close to an object   →  grab & drag")
    print("  TWO FISTS on the same object     →  rotate + scale")
    print("  PINCH                            →  spawn new object")
    print("  SPACE = cube  |  V = sphere  |  C = clear  |  Q = quit")
    print("=" * 58)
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
            print(f"[ar] Camera opened ({name})")
            break
        c.release()

    if cap is None or not cap.isOpened():
        print("[ar] ERROR: Cannot open camera.")
        print("     → System Settings → Privacy & Security → Camera")
        print("       Enable your terminal / IDE.")
        sys.exit(1)

    fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[ar] Frame size: {fw}×{fh}")

    # ── MediaPipe ────────────────────────────────────────────────────────────
    tracker = HandTracker()

    # ── scene ────────────────────────────────────────────────────────────────
    scene   = ARScene(fw, fh)

    # ── timing ───────────────────────────────────────────────────────────────
    fps_hist = deque(maxlen=30)
    t_start  = time.perf_counter()
    t_prev   = t_start

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, fw, fh)

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                time.sleep(0.01)
                continue

            frame = cv2.flip(frame, 1)   # selfie mirror

            now   = time.perf_counter()
            ts_ms = int((now - t_start) * 1000)
            dt    = max(now - t_prev, 1e-4)
            t_prev = now

            fps_hist.append(1.0 / dt)
            fps = sum(fps_hist) / len(fps_hist)

            # ── hand detection ────────────────────────────────────────────
            hands_list = tracker.detect(frame, ts_ms)
            hands_by_label: dict[str, DetectedHand] = {h.label: h for h in hands_list}

            # ── gesture maps (needed for HUD and skeleton) ─────────────────
            fist_map  = {l: _is_fist(h,  fw, fh) for l, h in hands_by_label.items()}
            pinch_map = {l: _is_pinch(h, fw, fh) for l, h in hands_by_label.items()}

            # ── draw subtle skeletons first (behind 3-D objects) ──────────
            for label, hand in hands_by_label.items():
                _draw_skeleton(frame, hand, fw, fh,
                               fist_map.get(label, False),
                               pinch_map.get(label, False))

            # ── update scene logic ─────────────────────────────────────────
            scene.update(hands_by_label, now, dt)

            # ── render 3-D objects ─────────────────────────────────────────
            scene.draw(frame, now)

            # ── HUD ────────────────────────────────────────────────────────
            scene.draw_hud(frame, fps, hands_by_label, fist_map, pinch_map)

            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                break
            elif key == ord("c"):
                scene.objects.clear()
                print("[ar] All objects cleared.")
            elif key == ord(" "):
                scene.spawn("cube")
                print("[ar] Cube spawned.")
            elif key == ord("v"):
                scene.spawn("sphere")
                print("[ar] Sphere spawned.")

    except KeyboardInterrupt:
        print("\n[ar] Interrupted by user.")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        tracker.close()
        print("[ar] Done.")


if __name__ == "__main__":
    main()
