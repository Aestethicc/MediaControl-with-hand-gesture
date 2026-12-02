"""Shared configuration and feature helpers for the gesture media controller.

Both ``collect_gestures.py`` and ``live_control.py`` import the normalization
logic and the MediaPipe setup from here so training and inference can never
drift apart.

All project paths are anchored to this file's directory, so the scripts work
regardless of the current working directory on Linux, macOS, or Windows.
"""

import sys
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR / "dataset" / "gestures.csv"
MODEL_PATH = BASE_DIR / "gesture_model.joblib"
HAND_MODEL_PATH = BASE_DIR / "models" / "hand_landmarker.task"
HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

FEATURE_COUNT = 63  # 21 landmarks * (x, y, z)

# Keyboard key used while recording -> dataset label.
GESTURE_LABELS = {
    ord("0"): "idle",
    ord("1"): "play_pause",
    ord("2"): "next_track",
    ord("3"): "prev_track",
}

# Dataset label -> (PyAutoGUI media key, human readable name).
ACTION_MAP = {
    "play_pause": ("playpause", "Play / Pause"),
    "next_track": ("nexttrack", "Next Track"),
    "prev_track": ("prevtrack", "Previous Track"),
}

# Landmark 0 is the wrist and is used as the origin for normalization.
WRIST_INDEX = 0


def landmarks_to_features(landmarks):
    """Return a wrist-relative, scale-normalized 63-dim feature list.

    ``landmarks`` is a sequence of 21 MediaPipe hand landmarks. Every landmark
    is translated so the wrist sits at the origin, then the whole vector is
    divided by its largest absolute component. This makes the features
    translation- and scale-invariant while preserving hand shape.
    """
    wrist = landmarks[WRIST_INDEX]
    features = []
    for lm in landmarks:
        features.extend((lm.x - wrist.x, lm.y - wrist.y, lm.z - wrist.z))

    max_val = max(abs(v) for v in features) or 1.0
    return [v / max_val for v in features]


def features_to_array(features):
    """Shape a feature list into the (1, 63) array scikit-learn expects."""
    return np.asarray(features, dtype=np.float64).reshape(1, -1)


def open_camera(index=0):
    """Open a webcam, preferring DirectShow on Windows.

    The default MSMF backend on Windows can be slow to start or fail on some
    devices, so we try DirectShow first and fall back to the default backend.
    """
    import cv2

    if sys.platform == "win32":
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(index)
        return cap

    return cv2.VideoCapture(index)


def ensure_hand_model(model_path=HAND_MODEL_PATH, url=HAND_MODEL_URL):
    """Return the hand model path, downloading it once if it is missing."""
    path = Path(model_path)
    if path.exists():
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Hand landmarker model not found. Downloading to {path} ...")
    try:
        import urllib.request

        urllib.request.urlretrieve(url, path)
    except Exception as exc:  # noqa: BLE001 - give a clear, actionable message
        raise FileNotFoundError(
            f"Could not download the hand landmarker model.\n"
            f"Download it manually with:\n"
            f"  curl -L -o {path} {url}\n"
            f"Original error: {exc}"
        ) from exc

    print("Model downloaded.")
    return path


def create_hand_landmarker(
    model_path=HAND_MODEL_PATH,
    running_mode="video",
    num_hands=2,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.6,
    min_tracking_confidence=0.6,
):
    """Create a MediaPipe Tasks hand landmarker.

    Uses the modern ``mediapipe.tasks`` API (the legacy ``mp.solutions`` API is
    gone in current MediaPipe releases). ``running_mode`` is one of
    ``"image"``, ``"video"`` or ``"live"``.
    """
    model_path = ensure_hand_model(model_path)

    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    modes = {
        "image": vision.RunningMode.IMAGE,
        "video": vision.RunningMode.VIDEO,
        "live": vision.RunningMode.LIVE_STREAM,
    }
    if running_mode not in modes:
        raise ValueError(f"running_mode must be one of {sorted(modes)}")

    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=modes[running_mode],
        num_hands=num_hands,
        min_hand_detection_confidence=min_hand_detection_confidence,
        min_hand_presence_confidence=min_hand_presence_confidence,
        min_tracking_confidence=min_tracking_confidence,
    )
    return vision.HandLandmarker.create_from_options(options)


def bgr_to_mp_image(frame):
    """Convert an OpenCV BGR frame into a MediaPipe Image."""
    import cv2
    import mediapipe as mp

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)


def draw_hand(frame, landmarks):
    """Draw hand landmarks and connections on a BGR frame."""
    from mediapipe.tasks.python import vision

    vision.drawing_utils.draw_landmarks(
        frame,
        landmarks,
        vision.HandLandmarksConnections.HAND_CONNECTIONS,
        vision.drawing_utils.DrawingSpec(
            color=(0, 0, 255), thickness=2, circle_radius=2
        ),
        vision.drawing_utils.DrawingSpec(color=(0, 200, 0), thickness=2),
    )
