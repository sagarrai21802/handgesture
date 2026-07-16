"""
config.py – All tunable application settings in one place.
Edit values here; no other file needs to be modified for tweaks.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).parent.resolve()
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
CAPTURES_DIR = PROJECT_ROOT / "captures"

# ---------------------------------------------------------------------------
# Camera
# ---------------------------------------------------------------------------
CAMERA_INDEX: int = 0          # Default webcam index
PREFERRED_WIDTH: int = 1280    # Preferred frame width (falls back to camera max)
PREFERRED_HEIGHT: int = 720    # Preferred frame height

# ---------------------------------------------------------------------------
# MediaPipe Hand Tracking
# ---------------------------------------------------------------------------
MAX_HANDS: int = 2
DETECTION_CONFIDENCE: float = 0.65   # min_hand_detection_confidence
PRESENCE_CONFIDENCE: float = 0.65    # min_hand_presence_confidence
TRACKING_CONFIDENCE: float = 0.65    # min_tracking_confidence

# ---------------------------------------------------------------------------
# Trail & Drawing
# ---------------------------------------------------------------------------
TRAIL_MAX_LENGTH: int = 75     # Max number of points stored per trail deque

# Exponential moving average smoothing (0 = no smoothing, 1 = frozen)
SMOOTHING_ALPHA: float = 0.55

# Minimum pixel distance before a new trail point is appended (avoids duplicates)
MIN_TRAIL_DISTANCE: int = 4

# ---------------------------------------------------------------------------
# Pinch Gesture
# ---------------------------------------------------------------------------
# Pinch threshold as a fraction of the palm scale (wrist → middle-MCP distance).
# Smaller = must pinch tighter to trigger.
PINCH_THRESHOLD_RATIO: float = 0.35

# Hold a pinch this long (seconds) to trigger "clear all trails"
PINCH_HOLD_DURATION: float = 0.8

# Minimum gap between toggling drawing state (prevents rapid toggling)
PINCH_DEBOUNCE_SECONDS: float = 0.4

# ---------------------------------------------------------------------------
# Colors  (OpenCV uses BGR order)
# ---------------------------------------------------------------------------
# Left hand — cyan / blue family
LEFT_COLOR_PRIMARY: tuple[int, int, int] = (255, 220, 50)    # Cyan-ish
LEFT_COLOR_SECONDARY: tuple[int, int, int] = (255, 100, 10)  # Deep blue

# Right hand — magenta / pink family
RIGHT_COLOR_PRIMARY: tuple[int, int, int] = (180, 60, 255)   # Magenta
RIGHT_COLOR_SECONDARY: tuple[int, int, int] = (100, 10, 200) # Deep purple-pink

# Cross-hand connection colours keyed by proximity level
CONNECTION_COLOR_FAR: tuple[int, int, int] = (255, 80, 30)    # Blue-purple
CONNECTION_COLOR_MED: tuple[int, int, int] = (120, 220, 50)   # Cyan-green
CONNECTION_COLOR_CLOSE: tuple[int, int, int] = (60, 140, 255) # Orange-pink

# HUD background
HUD_BG_COLOR: tuple[int, int, int] = (20, 20, 20)

# ---------------------------------------------------------------------------
# Cross-hand connection distance thresholds (normalized to frame diagonal)
# ---------------------------------------------------------------------------
CONNECTION_CLOSE_THRESH: float = 0.15   # fraction of frame diagonal → "close"
CONNECTION_FAR_THRESH: float = 0.45    # fraction of frame diagonal → "far"

# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------
SHOW_FPS: bool = True
FPS_HISTORY_LEN: int = 30    # frames used for moving-average FPS

# ---------------------------------------------------------------------------
# Trail fade / brush
# ---------------------------------------------------------------------------
# Time (seconds) before an ephemeral trail point fully disappears (rocket-tail mode)
EPHEMERAL_TRAIL_DURATION: float = 0.7

# Maximum brush stroke thickness (pixels) at the newest trail point
BRUSH_THICKNESS_MAX: int = 9

# ---------------------------------------------------------------------------
# Rectangle gesture palette  (BGR color, fill alpha 0-1)
# Randomly cycled each time the dual-pinch rectangle gesture starts
# ---------------------------------------------------------------------------
RECT_PALETTE: list[tuple[tuple[int, int, int], float]] = [
    ((180, 105, 255), 0.15),   # pink
    ((255, 80, 30),   0.15),   # blue
    ((0,   0,   0),   0.50),   # black semi-transparent
    ((240, 240, 240), 0.04),   # nearly transparent / white
    ((255, 220, 0),   0.15),   # cyan
    ((0,   165, 255), 0.20),   # orange
    ((147, 20,  255), 0.20),   # deep magenta
    ((0,   200, 100), 0.15),   # green
]

# ---------------------------------------------------------------------------
# Landmark circle radii
# ---------------------------------------------------------------------------
LANDMARK_RADIUS_NORMAL: int = 4
LANDMARK_RADIUS_TIP: int = 7   # fingertip landmarks (4, 8, 12, 16, 20)
FINGERTIP_INDICES: frozenset[int] = frozenset({4, 8, 12, 16, 20})
