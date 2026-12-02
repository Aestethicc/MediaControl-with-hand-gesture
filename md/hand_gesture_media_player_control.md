# Custom-Trained Touchless Media Player Control Using Hand Gesture Recognition

## Project Overview

**Custom-Trained Touchless Media Player Control** is an offline, API-free Computer Vision and Machine Learning project that lets you train your own personalized hand gestures to control multimedia applications (such as YouTube, Spotify, VLC, or local media players) via a standard webcam.

Instead of relying on rigid, hardcoded finger rules, this system extracts **21 3D hand landmarks** using **Google MediaPipe Hands**, normalizes them relative to your wrist, and trains a lightweight **Scikit-Learn Random Forest Classifier** (either locally or on **Google Colab**) using your own recorded gesture dataset.

---

## Key Features

* **Train Your Own Custom Gestures:** Record your own hand poses directly from your webcam into a CSV dataset and train a personalized model tailored to your hand geometry and camera angle.
* **Hybrid Training Workflow (Local + Google Colab):** Collect gesture coordinates locally on your laptop, train the model effortlessly on Google Colab (or locally), and deploy the exported `.joblib` model offline.
* **100% Offline Inference & API-Free:** Once trained, real-time prediction and media control run completely locally with zero cloud APIs or internet dependency.
* **Translation & Scale Invariant:** Landmark coordinates are normalized relative to the wrist joint, ensuring reliable detection regardless of where your hand is positioned in the camera frame.

---

## System Architecture & Workflow

1. **Data Collection (`collect_gestures.py`):** Captures live webcam frames, extracts 21 `(x, y, z)` landmarks (63 features) via MediaPipe, normalizes them, and saves labeled samples to `dataset/gestures.csv`.
2. **Model Training (`train_model.py` or Google Colab):** Loads `gestures.csv`, splits data into training and testing sets, trains a `RandomForestClassifier`, evaluates accuracy, and exports `gesture_model.joblib`.
3. **Real-Time Inference & Media Control (`live_control.py`):** Loads `gesture_model.joblib`, predicts your live hand gesture with a confidence threshold and cooldown timer, and triggers OS media keys via `PyAutoGUI`.

---

## Default Gesture Label Mapping

| Key During Recording | Dataset Label | Recommended Hand Pose | Media Action Triggered |
| :--- | :--- | :--- | :--- |
| **`0`** | `idle` | Relaxed / Neutral Hand | None (Prevents false triggers) |
| **`1`** | `play_pause` | Open Palm / Custom Pose 1 | `playpause` |
| **`2`** | `next_track` | Pointing Right / Custom Pose 2 | `nexttrack` |
| **`3`** | `prev_track` | Pointing Left / Custom Pose 3 | `prevtrack` |

*(You can easily customize or expand these labels and actions to match any gestures you prefer.)*

---

## Prerequisites & Installation

### 1. System Requirements
* Python 3.8 – 3.11
* Built-in or external USB Webcam
* Windows, macOS, or Linux OS

### 2. Install Local Dependencies
Run the following command in your terminal to install all required Python packages:

```bash
pip install opencv-python mediapipe scikit-learn pandas joblib pyautogui
```

---

## Step 1: Collect Your Own Gesture Dataset (`collect_gestures.py`)

Run this script on your laptop to record 150–300 samples per gesture. Slightly vary your hand distance and tilt during recording for better robustness.

```python
import csv
import os
import cv2
import mediapipe as mp

DATASET_PATH = "dataset/gestures.csv"
LABELS = {
    ord("0"): "idle",
    ord("1"): "play_pause",
    ord("2"): "next_track",
    ord("3"): "prev_track",
}

os.makedirs(os.path.dirname(DATASET_PATH), exist_ok=True)
if not os.path.exists(DATASET_PATH):
    with open(DATASET_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        header = ["label"] + [f"f{i}" for i in range(63)]
        writer.writerow(header)

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.6,
)

cap = cv2.VideoCapture(0)
current_label = "idle"
sample_count = 0

print("Controls: [0]=idle, [1]=play_pause, [2]=next_track, [3]=prev_track, [Q]=quit")

with open(DATASET_PATH, "a", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        if result.multi_hand_landmarks:
            hand_lm = result.multi_hand_landmarks[0]
            mp_draw.draw_landmarks(frame, hand_lm, mp_hands.HAND_CONNECTIONS)

            # Normalize coordinates relative to the wrist (landmark 0)
            wrist = hand_lm.landmark[0]
            features = []
            for lm in hand_lm.landmark:
                features.extend([lm.x - wrist.x, lm.y - wrist.y, lm.z - wrist.z])

            max_val = max(abs(v) for v in features) or 1.0
            normalized = [v / max_val for v in features]

            if current_label != "idle" or sample_count < 200:
                writer.writerow([current_label] + normalized)
                sample_count += 1

        cv2.putText(
            frame,
            f"Label: {current_label} | Samples: {sample_count}",
            (15, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )
        cv2.imshow("Collect Hand Gestures", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key in LABELS:
            current_label = LABELS[key]
            sample_count = 0

cap.release()
cv2.destroyAllWindows()
hands.close()
```

---

## Step 2: Train the Model (`train_model.py` or Google Colab)

You can run this script directly on your laptop **or** upload `dataset/gestures.csv` to **Google Colab**, execute the cells below, and download the resulting `gesture_model.joblib` file back into your project directory.

```python
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

# Load dataset (use "gestures.csv" if uploaded directly to Google Colab root)
df = pd.read_csv("dataset/gestures.csv")
X = df.drop(columns=["label"]).values
y = df["label"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("Classification Report:\n")
print(classification_report(y_test, y_pred))

joblib.dump(model, "gesture_model.joblib")
print("Model saved successfully as gesture_model.joblib")
```

---

## Step 3: Run Real-Time Media Control (`live_control.py`)

Place `gesture_model.joblib` in your project root directory, open any media player (YouTube, Spotify, VLC), and run `live_control.py`:

```python
import time
import cv2
import joblib
import mediapipe as mp
import numpy as np
import pyautogui

# Load the trained custom gesture model
model = joblib.load("gesture_model.joblib")

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.75,
    min_tracking_confidence=0.7,
)

cap = cv2.VideoCapture(0)

# Cooldown & confidence settings to prevent accidental triggers
CONFIDENCE_THRESHOLD = 0.80
COOLDOWN_SECONDS = 1.2
last_action_time = 0
status_text = "Ready - Show a gesture"

ACTION_MAP = {
    "play_pause": ("playpause", "Play / Pause"),
    "next_track": ("nexttrack", "Next Track"),
    "prev_track": ("prevtrack", "Previous Track"),
}

print("Running Custom Gesture Media Control... Press 'q' to exit.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)
    current_time = time.time()

    if result.multi_hand_landmarks:
        hand_lm = result.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(frame, hand_lm, mp_hands.HAND_CONNECTIONS)

        # Extract and normalize 63 features identically to training
        wrist = hand_lm.landmark[0]
        features = []
        for lm in hand_lm.landmark:
            features.extend([lm.x - wrist.x, lm.y - wrist.y, lm.z - wrist.z])

        max_val = max(abs(v) for v in features) or 1.0
        normalized = np.array([v / max_val for v in features]).reshape(1, -1)

        # Predict gesture and probability
        probs = model.predict_proba(normalized)[0]
        best_idx = int(np.argmax(probs))
        predicted_label = model.classes_[best_idx]
        confidence = probs[best_idx]

        if (
            predicted_label in ACTION_MAP
            and confidence >= CONFIDENCE_THRESHOLD
            and (current_time - last_action_time) > COOLDOWN_SECONDS
        ):
            key_cmd, label_display = ACTION_MAP[predicted_label]
            pyautogui.press(key_cmd)
            status_text = f"Action: {label_display} ({confidence:.0%})"
            last_action_time = current_time
        elif predicted_label == "idle":
            status_text = f"Idle ({confidence:.0%})"

    cv2.rectangle(frame, (10, 10), (480, 55), (0, 0, 0), -1)
    cv2.putText(
        frame,
        status_text,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 0),
        2,
    )
    cv2.imshow("Custom Gesture Media Player Control", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
hands.close()
```

---

## Best Practices for High Accuracy

* **Always Record an `idle` Class:** Including a neutral hand state prevents accidental media triggers when your hand simply enters the camera frame.
* **Maintain Consistent Feature Normalization:** Ensure the wrist-relative normalization logic remains identical across data collection (`collect_gestures.py`) and live inference (`live_control.py`).
* **Tune `CONFIDENCE_THRESHOLD` & `COOLDOWN_SECONDS`:** Increase `CONFIDENCE_THRESHOLD` (e.g., `0.85`) if false positives occur, or adjust `COOLDOWN_SECONDS` to match your preferred command pace.