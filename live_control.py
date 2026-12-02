"""Run real-time gesture recognition and control media playback.

Loads ``gesture_model.joblib``, predicts the live hand gesture, and presses the
matching OS media key with PyAutoGUI. A short confidence threshold, a majority
vote over recent frames, and a cooldown prevent accidental triggers.

Usage:
    python live_control.py
    python live_control.py --dry-run        # detect only, press no keys
"""

import argparse
import shutil
import subprocess
import time
from collections import Counter, deque

import cv2
import joblib
import numpy as np

import gesture_utils as gu


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--model", default=gu.MODEL_PATH)
    parser.add_argument("--threshold", type=float, default=0.80)
    parser.add_argument("--cooldown", type=float, default=1.2)
    parser.add_argument(
        "--window",
        type=int,
        default=5,
        help="Frames used for the majority-vote smoothing",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "playerctl", "pyautogui"],
        default="auto",
        help="How to send media commands (auto = playerctl if installed)",
    )
    parser.add_argument(
        "--player",
        default="",
        help="playerctl player name, e.g. spotify (empty = any active player)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Detect gestures but do not send media keys",
    )
    return parser.parse_args()


def load_model(path):
    try:
        return joblib.load(path)
    except FileNotFoundError:
        raise SystemExit(
            f"Model not found at '{path}'. Run train_model.py first."
        )
    except Exception as exc:  # noqa: BLE001 - surface a clear message
        raise SystemExit(f"Could not load model '{path}': {exc}")


def main():
    args = parse_args()
    model = load_model(args.model)

    if getattr(model, "n_features_in_", gu.FEATURE_COUNT) != gu.FEATURE_COUNT:
        raise SystemExit(
            f"Model expects {model.n_features_in_} features, "
            f"but this app produces {gu.FEATURE_COUNT}."
        )

    backend = args.backend
    if backend == "auto":
        backend = "playerctl" if shutil.which("playerctl") else "pyautogui"

    pyautogui = None
    if not args.dry_run:
        if backend == "playerctl":
            if not shutil.which("playerctl"):
                raise SystemExit(
                    "playerctl not found. Install it (sudo pacman -S playerctl) "
                    "or use --backend pyautogui."
                )
        else:
            try:
                import pyautogui as _pyautogui

                _pyautogui.FAILSAFE = False
                pyautogui = _pyautogui
            except Exception as exc:  # noqa: BLE001
                print(
                    f"Warning: PyAutoGUI is unavailable ({exc}). "
                    "Continuing in dry-run mode."
                )
    print(f"Media backend: {backend}")

    landmarker = gu.create_hand_landmarker(
        min_hand_detection_confidence=0.75,
        min_hand_presence_confidence=0.7,
        min_tracking_confidence=0.7,
    )
    cap = gu.open_camera(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera index {args.camera}.")

    history = deque(maxlen=max(1, args.window))
    last_action_time = 0.0
    status_text = "Ready - show a gesture"
    key_warning_shown = False
    prev_time = time.time()
    fps = 0.0

    print("Running custom gesture media control. Press 'q' to exit.")
    if args.dry_run:
        print("Dry run enabled: no media keys will be sent.")

    try:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                print("Failed to read a frame from the camera.")
                break

            frame = cv2.flip(frame, 1)
            result = landmarker.detect_for_video(
                gu.bgr_to_mp_image(frame), int(time.monotonic() * 1000)
            )
            current_time = time.time()

            if result.hand_landmarks:
                candidates = []  # (label, confidence) for each detected hand
                for hand_lm in result.hand_landmarks:
                    gu.draw_hand(frame, hand_lm)
                    features = gu.landmarks_to_features(hand_lm)
                    probs = model.predict_proba(gu.features_to_array(features))[0]
                    i = int(np.argmax(probs))
                    candidates.append((str(model.classes_[i]), float(probs[i])))

                # Prefer a confident non-idle gesture from either hand so an
                # idle hand does not cancel a gesture made by the other.
                actions = [
                    c for c in candidates
                    if c[0] != "idle" and c[1] >= args.threshold
                ]
                predicted_label, confidence = max(
                    actions or candidates, key=lambda c: c[1]
                )

                if confidence >= args.threshold:
                    history.append(predicted_label)
                else:
                    history.append(None)

                stable_label = majority_label(history)
                if stable_label == "idle":
                    status_text = f"Idle ({confidence:.0%})"
                    history.clear()
                elif stable_label in gu.ACTION_MAP:
                    if (current_time - last_action_time) > args.cooldown:
                        key_cmd, label_display = gu.ACTION_MAP[stable_label]
                        if not args.dry_run:
                            error = send_media_command(
                                key_cmd, backend, pyautogui, args.player
                            )
                            if error and not key_warning_shown:
                                print(f"Could not send media command: {error}")
                                key_warning_shown = True
                        status_text = f"Action: {label_display} ({confidence:.0%})"
                        last_action_time = current_time
                        history.clear()
                    else:
                        status_text = f"{stable_label} - cooling down"
                else:
                    status_text = f"Detected: {predicted_label} ({confidence:.0%})"
            else:
                history.clear()

            now = time.time()
            dt = now - prev_time
            prev_time = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps else 1.0 / dt

            draw_overlay(frame, status_text, fps, args.dry_run)
            cv2.imshow("Custom Gesture Media Player Control", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        landmarker.close()


# PyAutoGUI media key -> playerctl command.
PLAYERCTL_COMMANDS = {
    "playpause": "play-pause",
    "nexttrack": "next",
    "prevtrack": "previous",
}


def send_media_command(key_cmd, backend, pyautogui, player=""):
    """Send a media command. Returns an error string, or None on success."""
    if backend == "playerctl":
        cmd = ["playerctl"]
        if player:
            cmd += ["--player", player]
        cmd.append(PLAYERCTL_COMMANDS[key_cmd])
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True, timeout=3
            )
        except Exception as exc:  # noqa: BLE001
            return str(exc)
        if proc.returncode != 0:
            return (
                proc.stderr.strip()
                or "playerctl failed (is Spotify running and playing?)"
            )
        return None

    if pyautogui is None:
        return "PyAutoGUI is unavailable"
    try:
        pyautogui.press(key_cmd)
    except Exception as exc:  # noqa: BLE001
        return (
            f"{exc}. On Wayland, install playerctl or use an X11 session."
        )
    return None


def majority_label(history):
    """Return a label only when it dominates the recent confident frames."""
    confident = [label for label in history if label is not None]
    if not confident:
        return None
    label, count = Counter(confident).most_common(1)[0]
    needed = max(1, (len(history) + 1) // 2 + 1)  # strict majority of window
    if count >= needed and len(confident) >= needed:
        return label
    return None


def draw_overlay(frame, status_text, fps, dry_run):
    cv2.rectangle(frame, (10, 10), (520, 60), (0, 0, 0), -1)
    cv2.putText(
        frame,
        status_text,
        (20, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
    )
    mode = "DRY RUN" if dry_run else f"{fps:4.1f} FPS"
    cv2.putText(
        frame,
        mode,
        (20, frame.shape[0] - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 0),
        1,
    )


if __name__ == "__main__":
    main()
