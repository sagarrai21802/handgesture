# Hand Gesture Canvas

A real-time webcam application that turns your hands into a light-painting brush — no cloud API, no training, pure CPU inference on macOS Apple Silicon.

---

## Demo Behaviour

| Gesture / Key | Action |
|---|---|
| Move index finger | Draw glowing trail on canvas |
| **Pinch** (thumb ↔ index) | Toggle drawing ON/OFF for that hand |
| **Hold pinch ≥ 0.8 s** | Clear all trails |
| Two hands visible | Animated glowing line between index tips |
| `C` | Clear trails |
| `R` | Reset all drawing state |
| `S` | Save screenshot to `captures/` |
| `Q` / `Esc` | Quit |

---

## Requirements

- macOS 12+ (Apple Silicon or Intel)
- Python 3.11 or later
- Built-in or USB webcam
- Webcam permission granted to your terminal / IDE (see below)
- Internet connection on **first run only** (model download ~30 MB)

---

## Setup

```bash
# 1. Clone or copy the project folder
cd hand-gesture-canvas

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run
python main.py
```

---

## First-Run Model Download

On the first run, `hand_tracker.py` will automatically download the official
MediaPipe HandLandmarker model (~30 MB) into `models/hand_landmarker.task`.
Subsequent runs use the cached file with no internet required.

If the download fails (firewall, no connection, etc.) you can place the file
manually:

```
https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
→ models/hand_landmarker.task
```

---

## macOS Camera Permission

1. Open **System Settings** → **Privacy & Security** → **Camera**.
2. Scroll to find **Terminal**, **iTerm2**, **VS Code**, or whichever app you
   use to run the script.
3. Toggle it **ON**.
4. Restart the terminal / IDE and rerun `python main.py`.

> If your launcher is not listed, run the script once, deny the prompt, then
> open System Settings — the launcher will now appear in the list.

---

## Troubleshooting

### Black / blank camera feed
- Grant camera permission (see above) and restart the terminal.
- Check that no other app (Zoom, FaceTime) has locked the camera.

### "Could not open camera at index 0"
- Try `CAMERA_INDEX = 1` or `2` in `config.py`.
- Run `python -c "import cv2; print(cv2.VideoCapture(0).isOpened())"` to test.

### MediaPipe / model download failure
- Confirm internet connectivity.
- Place the `.task` file manually (URL above).
- Check that `models/` is writable.

### Slow FPS (< 15)
- Close other applications consuming CPU.
- Reduce `PREFERRED_WIDTH` / `PREFERRED_HEIGHT` in `config.py` (e.g. 640×480).
- Lower `MAX_HANDS` to `1`.

### Hands not detected
- Ensure good lighting on your hands.
- Keep hands within 30–80 cm of the camera.
- Try lowering `DETECTION_CONFIDENCE` to `0.5` in `config.py`.

---

## Architecture

```
hand-gesture-canvas/
├── main.py           ← App entry point, camera loop, keyboard input
├── hand_tracker.py   ← MediaPipe HandLandmarker wrapper (VIDEO mode)
├── gestures.py       ← Geometry helpers + PinchState FSM
├── renderer.py       ← All visual state: trails, skeleton, HUD, overlays
├── config.py         ← Every tunable constant in one place
├── requirements.txt
├── README.md
├── .gitignore
└── models/
    └── hand_landmarker.task  ← Auto-downloaded on first run
```

**Data flow per frame:**

```
Camera → Flip → HandTracker.detect() → DetectedHand list
  → handle_gestures()   (pinch FSM)
  → draw_hand_skeleton() (per hand)
  → update_trail()       (per hand)
  → draw_trails()        (overlay)
  → draw_cross_hand_connection() (overlay)
  → addWeighted blend
  → draw_hud()
  → imshow()
```

---

## How Pinch Detection Works

Rather than using a fixed pixel distance (which would break as you move closer
to or farther from the camera), the detector measures the **palm scale**: the
distance in pixels from your wrist (landmark 0) to your middle-finger MCP
(landmark 9). The pinch threshold is then:

```
threshold = palm_scale × PINCH_THRESHOLD_RATIO   (default 0.35)
```

A pinch fires when the distance between thumb tip (landmark 4) and index tip
(landmark 8) falls below this threshold. Adjust `PINCH_THRESHOLD_RATIO` in
`config.py` to make the gesture tighter or looser.

---

## No Training. No Cloud.

This project uses **only** MediaPipe's pretrained hand landmark model. There is
no model training step, no cloud API call, and no external paid service. All
inference runs locally on your CPU.

---

## License

MIT
# handgesture
