# VBoard

VBoard is a small webcam whiteboard. Raise your index finger to draw. Raise index + middle fingers together to erase. The eraser uses a fast two-frame activation with a stricter gesture check.

## Run

```bash
uv sync
uv run python cam_draw.py
```

On Windows you can also run:

```bat
run.bat
```

## Controls

- `1-5` - change color
- `[` / `]` - brush size
- `,` / `.` - eraser size
- `C` - clear canvas
- `S` - save canvas and current view to `captures/`
- `F` - fullscreen
- `H` - help
- `D` - debug info
- `L` - hand landmarks
- `Q` or `Esc` - quit

## Notes

If the eraser is still too slow or too sensitive, tune these constants in `cam_draw.py`:

```python
ERASE_ENTER_FRAMES = 2
ERASE_TIP_MAX_DISTANCE = 0.170
ERASE_TIP_Y_MAX_DELTA = 0.105
```

The script supports both MediaPipe APIs:

- old `mp.solutions.hands`
- new `mediapipe.tasks` / `HandLandmarker`

The Tasks API uses the bundled `hand_landmarker.task` model when available. If neither a local model in `models/` nor the bundled model is available, the script downloads the official MediaPipe model on first run.

## Requirements

- Python 3.10–3.12
- [uv](https://docs.astral.sh/uv/)
- A webcam

On Debian or Ubuntu, the MediaPipe Tasks backend may require the system packages `libgles2` and `libegl1`.
