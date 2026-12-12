from __future__ import annotations

import importlib
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Iterable

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")

import cv2
import numpy as np


# -------------------- settings --------------------
BASE_DIR = Path(__file__).resolve().parent
CAPTURE_DIR = BASE_DIR / "captures"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "hand_landmarker.task"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"

CAMERA_INDEX = 0
CAMERA_W = 1280
CAMERA_H = 720
TARGET_FPS = 60
WINDOW_NAME = "VBoard"

# Cursor and gesture tuning.
SMOOTHING = 0.42
MAX_DRAW_JUMP = 110
INDEX_UP_GAP = 0.022
MIDDLE_ERASE_GAP = 0.045
FINGER_EXTEND_RATIO = 1.10
ERASE_TIP_MAX_DISTANCE = 0.170
ERASE_TIP_Y_MAX_DELTA = 0.105
ERASE_ENTER_FRAMES = 2
ERASE_EXIT_FRAMES = 2
DRAW_ENTER_FRAMES = 1
IDLE_ENTER_FRAMES = 3
MIN_DETECTION_CONFIDENCE = 0.62
MIN_TRACKING_CONFIDENCE = 0.58

PALETTE: list[tuple[str, tuple[int, int, int]]] = [
    ("green", (0, 180, 70)),
    ("blue", (210, 140, 0)),
    ("pink", (200, 0, 150)),
    ("orange", (0, 110, 220)),
    ("white", (230, 230, 230)),
]


@dataclass
class WhiteboardState:
    canvas: np.ndarray
    brush_size: int = 8
    eraser_size: int = 44
    color_index: int = 0
    mode: str = "IDLE"
    candidate_mode: str = "IDLE"
    candidate_frames: int = 0
    cursor: np.ndarray | None = None
    prev_draw_point: np.ndarray | None = None
    show_hud: bool = True
    show_help: bool = False
    show_debug: bool = False
    show_landmarks: bool = False
    fullscreen: bool = False
    debug: dict[str, object] = field(default_factory=dict)

    @property
    def color(self) -> tuple[int, int, int]:
        return PALETTE[self.color_index][1]

    @property
    def color_name(self) -> str:
        return PALETTE[self.color_index][0]

    def clear(self) -> None:
        self.canvas[:] = 0
        self.prev_draw_point = None

    def resize_canvas(self, width: int, height: int) -> None:
        old_canvas = self.canvas
        new_canvas = np.zeros((height, width, 3), dtype=np.uint8)
        h = min(height, old_canvas.shape[0])
        w = min(width, old_canvas.shape[1])
        new_canvas[:h, :w] = old_canvas[:h, :w]
        self.canvas = new_canvas
        self.cursor = None
        self.prev_draw_point = None


# -------------------- MediaPipe compatibility --------------------
def load_legacy_hands_module() -> object | None:
    """Return old MediaPipe Hands API when this installed build still has it."""
    try:
        import mediapipe as mp  # type: ignore

        solutions = getattr(mp, "solutions", None)
        hands = getattr(solutions, "hands", None) if solutions is not None else None
        if hands is not None:
            return hands
    except Exception:
        pass

    for module_name in (
        "mediapipe.solutions.hands",
        "mediapipe.python.solutions.hands",
    ):
        try:
            return importlib.import_module(module_name)
        except Exception:
            continue

    return None


def ensure_hand_landmarker_model() -> Path:
    if MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 1_000_000:
        return MODEL_PATH

    bundled_model = BASE_DIR / "hand_landmarker.task"
    if bundled_model.is_file() and bundled_model.stat().st_size > 1_000_000:
        return bundled_model

    MODEL_DIR.mkdir(exist_ok=True)
    print("[INFO] Downloading MediaPipe hand model on first run...")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    except (urllib.error.URLError, OSError) as exc:
        raise RuntimeError(
            "Could not download hand_landmarker.task.\n"
            f"Download it manually and put it here: {MODEL_PATH}\n"
            f"Model URL: {MODEL_URL}"
        ) from exc

    if not MODEL_PATH.exists() or MODEL_PATH.stat().st_size <= 1_000_000:
        raise RuntimeError(f"Downloaded model looks broken: {MODEL_PATH}")

    return MODEL_PATH


class HandDetector:
    def __init__(self) -> None:
        self.backend = "unknown"
        self.detector: object | None = None
        self.mp: object | None = None

        legacy_hands = load_legacy_hands_module()
        if legacy_hands is not None:
            self.backend = "mediapipe.solutions"
            self.detector = legacy_hands.Hands(
                static_image_mode=False,
                max_num_hands=1,
                model_complexity=0,
                min_detection_confidence=MIN_DETECTION_CONFIDENCE,
                min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
            )
            return

        try:
            import mediapipe as mp  # type: ignore
            from mediapipe.tasks import python as mp_python  # type: ignore
            from mediapipe.tasks.python import vision  # type: ignore
        except Exception as exc:
            raise RuntimeError(
                "MediaPipe is installed, but neither old Hands API nor new Tasks API is available.\n"
                "Run: uv add --upgrade mediapipe opencv-python numpy"
            ) from exc

        model_path = ensure_hand_landmarker_model()
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=MIN_DETECTION_CONFIDENCE,
            min_hand_presence_confidence=0.52,
            min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
        )
        self.backend = "mediapipe.tasks"
        self.mp = mp
        self.detector = vision.HandLandmarker.create_from_options(options)

    def __enter__(self) -> "HandDetector":
        print(f"[OK] Hand detector backend: {self.backend}")
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        if self.detector is not None and hasattr(self.detector, "close"):
            self.detector.close()

    def process(self, rgb_frame: np.ndarray, timestamp_ms: int) -> list[object] | None:
        if self.detector is None:
            return None

        if self.backend == "mediapipe.solutions":
            rgb_frame.flags.writeable = False
            result = self.detector.process(rgb_frame)  # type: ignore[attr-defined]
            if result.multi_hand_landmarks:
                return list(result.multi_hand_landmarks[0].landmark)
            return None

        if self.mp is None:
            return None

        rgb_frame = np.ascontiguousarray(rgb_frame)
        mp_image = self.mp.Image(  # type: ignore[attr-defined]
            image_format=self.mp.ImageFormat.SRGB,  # type: ignore[attr-defined]
            data=rgb_frame,
        )
        result = self.detector.detect_for_video(mp_image, timestamp_ms)  # type: ignore[attr-defined]
        if result.hand_landmarks:
            return list(result.hand_landmarks[0])
        return None


# -------------------- camera --------------------
def open_camera(index: int = CAMERA_INDEX) -> cv2.VideoCapture:
    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)

    if not cap.isOpened():
        raise RuntimeError(
            f"Camera {index} did not open. Close apps using the webcam or change CAMERA_INDEX."
        )

    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_H)
    cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    ok, _ = cap.read()
    if not ok:
        cap.release()
        raise RuntimeError("Camera opened, but did not return frames.")

    return cap


# -------------------- geometry and gestures --------------------
def landmark_xy(landmark: object) -> tuple[float, float]:
    return float(landmark.x), float(landmark.y)


def norm_dist(a: object, b: object) -> float:
    ax, ay = landmark_xy(a)
    bx, by = landmark_xy(b)
    return float(np.hypot(ax - bx, ay - by))


def is_finger_extended(
    landmarks: list[object],
    tip: int,
    pip: int,
    mcp: int,
    gap: float,
    ratio: float = FINGER_EXTEND_RATIO,
) -> bool:
    wrist = landmarks[0]
    tip_lm = landmarks[tip]
    pip_lm = landmarks[pip]
    mcp_lm = landmarks[mcp]

    points_up = tip_lm.y < pip_lm.y - gap
    away_from_wrist = norm_dist(wrist, tip_lm) > norm_dist(wrist, pip_lm) * ratio
    away_from_mcp = norm_dist(mcp_lm, tip_lm) > norm_dist(mcp_lm, pip_lm) * ratio
    return bool(points_up and away_from_wrist and away_from_mcp)


def classify_hand_candidate(landmarks: Iterable[object]) -> tuple[str, dict[str, object]]:
    lm = list(landmarks)
    index_up = is_finger_extended(lm, 8, 6, 5, INDEX_UP_GAP, 1.08)
    middle_up_soft = is_finger_extended(lm, 12, 10, 9, INDEX_UP_GAP, 1.08)
    middle_up_erase = is_finger_extended(lm, 12, 10, 9, MIDDLE_ERASE_GAP, 1.16)
    ring_up = is_finger_extended(lm, 16, 14, 13, INDEX_UP_GAP, 1.08)
    pinky_up = is_finger_extended(lm, 20, 18, 17, INDEX_UP_GAP, 1.08)
    index_middle_distance = norm_dist(lm[8], lm[12])
    index_middle_y_delta = abs(float(lm[8].y) - float(lm[12].y))

    # For erasing we require a real two-finger pose, not just a noisy middle
    # landmark while the user is drawing with one finger. The tips must be
    # reasonably close and on a similar vertical level.
    eraser_ready = (
        index_up
        and middle_up_erase
        and not ring_up
        and not pinky_up
        and index_middle_distance <= ERASE_TIP_MAX_DISTANCE
        and index_middle_y_delta <= ERASE_TIP_Y_MAX_DELTA
    )

    if eraser_ready:
        mode = "ERASE"
    elif index_up and not middle_up_soft:
        mode = "DRAW"
    else:
        mode = "IDLE"

    return mode, {
        "index_up": index_up,
        "middle_soft": middle_up_soft,
        "middle_erase": middle_up_erase,
        "ring_up": ring_up,
        "pinky_up": pinky_up,
        "i_m_dist": round(index_middle_distance, 3),
        "i_m_y": round(index_middle_y_delta, 3),
        "candidate": mode,
    }


def stabilize_mode(state: WhiteboardState, candidate: str) -> str:
    if candidate == state.candidate_mode:
        state.candidate_frames += 1
    else:
        state.candidate_mode = candidate
        state.candidate_frames = 1

    if candidate == "ERASE":
        # Fast entry: 2 frames is enough when the gesture itself is strict.
        # At 30 FPS this feels almost instant, but still filters single-frame noise.
        if state.candidate_frames >= ERASE_ENTER_FRAMES or state.mode == "ERASE":
            return "ERASE"
        # While the eraser is being confirmed, stop drawing immediately.
        return "IDLE"

    if state.mode == "ERASE" and candidate != "ERASE" and state.candidate_frames < ERASE_EXIT_FRAMES:
        # MediaPipe can lose the middle finger for a frame. Keep erasing briefly
        # instead of blinking back to draw/idle.
        return "ERASE"

    if candidate == "DRAW":
        if state.candidate_frames >= DRAW_ENTER_FRAMES:
            return "DRAW"
        return "DRAW" if state.mode == "DRAW" else "IDLE"

    if state.candidate_frames >= IDLE_ENTER_FRAMES:
        return "IDLE"

    # Tiny hand-tracking failures should not cut the line immediately.
    return state.mode


def landmarks_to_points(landmarks: Iterable[object], width: int, height: int) -> list[tuple[int, int]]:
    points: list[tuple[int, int]] = []
    for lm in landmarks:
        x = int(np.clip(lm.x * width, 0, width - 1))
        y = int(np.clip(lm.y * height, 0, height - 1))
        points.append((x, y))
    return points


def smooth_point(previous: np.ndarray | None, target: tuple[int, int]) -> np.ndarray:
    target_arr = np.asarray(target, dtype=np.float32)
    if previous is None:
        return target_arr
    return previous * (1.0 - SMOOTHING) + target_arr * SMOOTHING


def update_board(state: WhiteboardState, hand_landmarks: Iterable[object] | None, width: int, height: int) -> None:
    if hand_landmarks is None:
        state.mode = "IDLE"
        state.candidate_mode = "IDLE"
        state.candidate_frames = 0
        state.prev_draw_point = None
        state.debug = {"hand": False}
        return

    lm = list(hand_landmarks)
    points = landmarks_to_points(lm, width, height)
    candidate, fingers = classify_hand_candidate(lm)
    previous_mode = state.mode
    state.mode = stabilize_mode(state, candidate)

    if state.mode == "ERASE":
        # Use the middle between index and middle fingertips. It feels much less crooked.
        target = ((points[8][0] + points[12][0]) // 2, (points[8][1] + points[12][1]) // 2)
    else:
        target = points[8]

    if previous_mode != state.mode:
        # Do not glide slowly from the drawing cursor to the eraser cursor.
        # The old smoothing made eraser activation feel delayed.
        state.cursor = np.asarray(target, dtype=np.float32)
    else:
        state.cursor = smooth_point(state.cursor, target)
    cursor_i = state.cursor.astype(int)

    state.debug = {
        "hand": True,
        **fingers,
        "stable": state.mode,
        "frames": state.candidate_frames,
        "cursor": tuple(cursor_i),
    }

    if state.mode == "DRAW":
        if state.prev_draw_point is None:
            state.prev_draw_point = cursor_i.copy()
            return

        jump = float(np.linalg.norm(cursor_i - state.prev_draw_point))
        if jump <= MAX_DRAW_JUMP:
            cv2.line(
                state.canvas,
                tuple(state.prev_draw_point),
                tuple(cursor_i),
                state.color,
                state.brush_size,
                lineType=cv2.LINE_AA,
            )
        else:
            # Keep the cursor, but do not connect huge jumps across the screen.
            state.prev_draw_point = None
            return

        state.prev_draw_point = cursor_i.copy()
        return

    if state.mode == "ERASE":
        cv2.circle(
            state.canvas,
            tuple(cursor_i),
            state.eraser_size,
            (0, 0, 0),
            thickness=-1,
            lineType=cv2.LINE_AA,
        )
        state.prev_draw_point = None
        return

    state.prev_draw_point = None


# -------------------- drawing UI --------------------
def compose(frame: np.ndarray, canvas: np.ndarray) -> np.ndarray:
    base = cv2.convertScaleAbs(frame, alpha=0.86, beta=-4)
    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    mask = gray > 0

    output = base.copy()
    if np.any(mask):
        blended = cv2.addWeighted(base, 0.30, canvas, 0.90, 0)
        output[mask] = blended[mask]
    return output


def draw_landmarks(frame: np.ndarray, points: list[tuple[int, int]]) -> None:
    for x, y in points:
        cv2.circle(frame, (x, y), 3, (80, 220, 80), -1, lineType=cv2.LINE_AA)


def draw_cursor(frame: np.ndarray, state: WhiteboardState) -> None:
    if state.cursor is None:
        return

    x, y = state.cursor.astype(int)
    if state.mode == "DRAW":
        cv2.circle(frame, (x, y), state.brush_size + 5, state.color, 2, lineType=cv2.LINE_AA)
    elif state.mode == "ERASE":
        cv2.circle(frame, (x, y), state.eraser_size, (235, 235, 235), 2, lineType=cv2.LINE_AA)
    else:
        cv2.circle(frame, (x, y), 8, (185, 185, 185), 1, lineType=cv2.LINE_AA)


def put_text(frame: np.ndarray, text: str, x: int, y: int, scale: float = 0.55) -> None:
    cv2.putText(
        frame,
        text,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (225, 225, 225),
        1,
        lineType=cv2.LINE_AA,
    )


def draw_hud(frame: np.ndarray, state: WhiteboardState, fps: float) -> None:
    frame_h, frame_w = frame.shape[:2]
    lines = [
        f"Mode: {state.mode}   FPS: {fps:4.1f}   Backend-ready",
        f"Ink: {state.color_name}   Brush: {state.brush_size}px   Eraser: {state.eraser_size}px",
        "1-5 color   [ ] brush   , . eraser   C clear   S save",
        "F fullscreen   H help   D debug   L landmarks   Q/Esc quit",
    ]
    if state.show_help:
        lines.extend(
            [
                "Draw: only index finger. Erase: index + middle fingers held together.",
                "Tip: keep ring and pinky folded while erasing, otherwise eraser will not activate.",
            ]
        )
    if state.show_debug:
        lines.extend([f"{key}: {value}" for key, value in state.debug.items()])

    x0 = 16
    y0 = 16
    line_step = 23
    palette_top_padding = 18
    palette_bottom_padding = 20
    text_top = y0 + 32
    palette_y = text_top + len(lines) * line_step + palette_top_padding
    box_height = (palette_y - y0) + palette_bottom_padding
    box_width = min(frame_w - 32, 900)

    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + box_width, y0 + box_height), (8, 8, 8), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    for i, text in enumerate(lines):
        put_text(frame, text, x0 + 18, text_top + i * line_step, 0.54)

    start_x = x0 + 26
    for i, (_, color) in enumerate(PALETTE):
        cx = start_x + i * 38
        thickness = 3 if i == state.color_index else -1
        cv2.circle(frame, (cx, palette_y), 11, color, thickness, lineType=cv2.LINE_AA)


def save_canvas(state: WhiteboardState, composed: np.ndarray | None = None) -> None:
    CAPTURE_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    canvas_path = CAPTURE_DIR / f"vboard_canvas_{stamp}.png"
    cv2.imwrite(str(canvas_path), state.canvas)

    if composed is not None:
        view_path = CAPTURE_DIR / f"vboard_view_{stamp}.png"
        cv2.imwrite(str(view_path), composed)
        print(f"[OK] Saved: {canvas_path.name}, {view_path.name}")
    else:
        print(f"[OK] Saved: {canvas_path.name}")


def handle_key(key: int, state: WhiteboardState, current_view: np.ndarray) -> bool:
    if key == -1 or key == 255:
        return True
    if key in (27, ord("q"), ord("Q")):
        return False

    if ord("1") <= key <= ord(str(len(PALETTE))):
        state.color_index = key - ord("1")
    elif key in (ord("["), ord("{")):
        state.brush_size = max(2, state.brush_size - 2)
    elif key in (ord("]"), ord("}")):
        state.brush_size = min(64, state.brush_size + 2)
    elif key in (ord(","), ord("<")):
        state.eraser_size = max(12, state.eraser_size - 4)
    elif key in (ord("."), ord(">")):
        state.eraser_size = min(140, state.eraser_size + 4)
    elif key in (ord("c"), ord("C")):
        state.clear()
    elif key in (ord("s"), ord("S")):
        save_canvas(state, current_view)
    elif key == 9:
        state.show_hud = not state.show_hud
    elif key in (ord("h"), ord("H")):
        state.show_help = not state.show_help
        state.show_hud = True
    elif key in (ord("d"), ord("D")):
        state.show_debug = not state.show_debug
        state.show_hud = True
    elif key in (ord("l"), ord("L")):
        state.show_landmarks = not state.show_landmarks
    elif key in (ord("f"), ord("F")):
        state.fullscreen = not state.fullscreen
        prop = cv2.WINDOW_FULLSCREEN if state.fullscreen else cv2.WINDOW_NORMAL
        cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, prop)

    return True


def main() -> None:
    cv2.setUseOptimized(True)

    cap = open_camera()

    ok, frame = cap.read()
    if not ok:
        cap.release()
        raise RuntimeError("Camera did not return the first frame.")

    frame = cv2.flip(frame, 1)
    height, width = frame.shape[:2]
    state = WhiteboardState(canvas=np.zeros((height, width, 3), dtype=np.uint8))

    print(f"[OK] Camera frame: {width}x{height}")
    print("[INFO] Press F for fullscreen. Press H for help.")

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, width, height)

    fps = 0.0
    last_time = time.perf_counter()
    pending_frame: np.ndarray | None = frame

    with HandDetector() as hands:
        try:
            while True:
                if pending_frame is None:
                    ok, frame = cap.read()
                    if not ok:
                        print("[WARN] Camera frame was not received.")
                        break
                    frame = cv2.flip(frame, 1)
                else:
                    frame = pending_frame
                    pending_frame = None

                height, width = frame.shape[:2]
                if state.canvas.shape[:2] != (height, width):
                    state.resize_canvas(width, height)

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                timestamp_ms = int(time.perf_counter() * 1000)
                hand_landmarks = hands.process(rgb, timestamp_ms)

                points: list[tuple[int, int]] = []
                if hand_landmarks:
                    points = landmarks_to_points(hand_landmarks, width, height)

                update_board(state, hand_landmarks, width, height)
                view = compose(frame, state.canvas)

                if state.show_landmarks and points:
                    draw_landmarks(view, points)
                draw_cursor(view, state)

                now = time.perf_counter()
                instant_fps = 1.0 / max(now - last_time, 1e-6)
                fps = instant_fps if fps == 0.0 else fps * 0.88 + instant_fps * 0.12
                last_time = now

                if state.show_hud:
                    draw_hud(view, state, fps)

                cv2.imshow(WINDOW_NAME, view)
                key = cv2.waitKey(1) & 0xFF
                if not handle_key(key, state, view):
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
