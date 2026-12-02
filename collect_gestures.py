"""Record a custom hand-gesture dataset from the webcam.

Each frame with a detected hand is converted to 63 normalized landmark
coordinates and appended to ``dataset/gestures.csv`` under the currently
selected label. Use the number keys to switch labels while recording.

Usage:
    python collect_gestures.py
    python collect_gestures.py --target 300 --camera 0
"""

import argparse
import csv
import time
from pathlib import Path

import cv2

import gesture_utils as gu


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="Webcam index")
    parser.add_argument(
        "--dataset", default=gu.DATASET_PATH, help="Output CSV path"
    )
    parser.add_argument(
        "--target",
        type=int,
        default=300,
        help="Maximum samples to record per label",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=2,
        help="Record one sample every N detected frames",
    )
    return parser.parse_args()


def ensure_dataset(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.stat().st_size == 0:
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["label"] + [f"f{i}" for i in range(gu.FEATURE_COUNT)])


def load_counts(path):
    """Count existing samples per label so runs can be resumed."""
    path = Path(path)
    counts = {label: 0 for label in gu.GESTURE_LABELS.values()}
    if not path.exists():
        return counts
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if row and row[0] in counts:
                counts[row[0]] += 1
    return counts


def main():
    args = parse_args()
    if args.target < 1 or args.stride < 1:
        raise SystemExit("--target and --stride must both be at least 1.")
    ensure_dataset(args.dataset)
    counts = load_counts(args.dataset)

    landmarker = gu.create_hand_landmarker(
        min_hand_detection_confidence=0.7,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    cap = gu.open_camera(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera index {args.camera}.")

    labels = gu.GESTURE_LABELS
    current_key = ord("0")
    current_label = labels[current_key]
    frame_index = 0

    print("Controls:")
    for key, label in labels.items():
        print(f"  [{chr(key)}] {label}")
    print("  [Q] quit")
    print(f"Recording up to {args.target} samples per label.\n")

    try:
        with open(args.dataset, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            while cap.isOpened():
                ok, frame = cap.read()
                if not ok:
                    print("Failed to read a frame from the camera.")
                    break

                frame = cv2.flip(frame, 1)
                result = landmarker.detect_for_video(
                    gu.bgr_to_mp_image(frame), int(time.monotonic() * 1000)
                )
                frame_index += 1

                for hand_lm in result.hand_landmarks:
                    gu.draw_hand(frame, hand_lm)

                    can_record = (
                        counts[current_label] < args.target
                        and frame_index % args.stride == 0
                    )
                    if can_record:
                        features = gu.landmarks_to_features(hand_lm)
                        writer.writerow([current_label] + features)
                        counts[current_label] += 1

                draw_overlay(frame, current_label, counts, args.target)
                cv2.imshow("Collect Hand Gestures", frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key in labels:
                    current_key = key
                    current_label = labels[key]
    finally:
        cap.release()
        cv2.destroyAllWindows()
        landmarker.close()

    print("\nSamples recorded:")
    for label, count in counts.items():
        print(f"  {label:<12} {count}")


def draw_overlay(frame, current_label, counts, target):
    lines = [
        f"Label: {current_label}",
        f"Current: {counts[current_label]}/{target}",
    ]
    for i, line in enumerate(lines):
        cv2.putText(
            frame,
            line,
            (15, 35 + i * 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )

    # Small per-label progress readout along the bottom.
    y = frame.shape[0] - 15
    for label, count in counts.items():
        text = f"{label}:{count}"
        cv2.putText(
            frame,
            text,
            (15, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 0),
            1,
        )
        y -= 20


if __name__ == "__main__":
    main()
