# Custom-Trained Touchless Media Player Control

Offline hand-gesture media controller. Record your own gestures with a webcam,
train a small RandomForest model on the extracted 21 hand landmarks, then run
real-time inference that presses OS media keys (play/pause, next, previous).

The project uses the modern **MediaPipe Tasks** hand-landmarker API and
**scikit-learn**. No cloud APIs are used at runtime.

## Project layout

```
.
├── collect_gestures.py   # record dataset/gestures.csv from the webcam
├── train_model.py        # train and export gesture_model.joblib
├── live_control.py       # real-time prediction + media key control
├── gesture_utils.py      # shared labels, normalization, MediaPipe setup
├── package.py            # build a small source-only release zip
├── package.sh            # convenience wrapper for package.py
├── models/
│   └── hand_landmarker.task   # MediaPipe hand model asset (bundled)
├── notebooks/
│   └── train_colab.ipynb # optional Google Colab training workflow
├── dataset/              # recorded gesture CSV (git-ignored)
└── requirements.txt
```

## 1. Setup

MediaPipe does not support the newest Python releases, so use **Python 3.11 or
3.12**. A `.venv` with Python 3.12 is already created in this project. To
recreate it, use [uv](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate        # fish: source .venv/bin/activate.fish
uv pip install -r requirements.txt
```

The MediaPipe hand-landmarker model (`models/hand_landmarker.task`) is bundled
with the project. If it is ever missing, the app downloads it automatically on
first run.

### Windows setup

1. Install **Python 3.12** from <https://www.python.org/downloads/> and tick
   "Add python.exe to PATH".
2. Open **PowerShell** or **Command Prompt** in the project folder:

   ```bat
   py -3.12 -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. Run the scripts with `python`:

   ```bat
   python collect_gestures.py
   python train_model.py
   python live_control.py
   ```

Notes for Windows:

- Do **not** copy the Linux `.venv` folder to Windows; create a fresh one.
- The app opens the camera through DirectShow, which is usually more reliable
  than the default backend.
- PyAutoGUI maps `playpause`, `nexttrack`, and `prevtrack` to the Windows media
  keys, so the same labels work unchanged.

## 2. Collect a dataset

```bash
python collect_gestures.py
```

Controls while the window is focused:

| Key | Label        | Suggested pose        | Media action |
| --- | ------------ | --------------------- | ------------ |
| `0` | `idle`       | relaxed / neutral     | none         |
| `1` | `play_pause` | open palm             | play/pause   |
| `2` | `next_track` | point right           | next track   |
| `3` | `prev_track` | point left            | previous     |
| `q` | quit         |                       |              |

Samples are appended to `dataset/gestures.csv`. Record roughly 150-300 samples
per gesture while varying distance, tilt, and position. Always record a healthy
`idle` class so a hand entering the frame does not trigger an action.

Useful options: `--target 300` (max samples per label), `--stride 2` (record
every other detected frame), `--camera 0`.

## 3. Train the model

Locally:

```bash
python train_model.py
```

Or upload `dataset/gestures.csv` to `notebooks/train_colab.ipynb` and download
the resulting `gesture_model.joblib`.

The script validates the dataset, runs a small cross-validated hyper-parameter
search, prints test accuracy and a confusion matrix, and saves the model to
`gesture_model.joblib`.

## 4. Run real-time control

Open a media player (YouTube, Spotify, VLC, ...), then:

```bash
python live_control.py
```

Detection is stabilized with a confidence threshold (`--threshold`, default
0.80), a majority vote over recent frames (`--window`, default 5), and a
cooldown (`--cooldown`, default 1.2 s). Use `--dry-run` to test detection
without sending keys.

## 5. Packaging a small release

The virtual environment is hundreds of megabytes, so never ship it. Build a
source-only zip instead:

```bash
./package.sh            # Linux/macOS
python package.py       # Windows or any platform
```

This creates `dist/uas-ai.zip` (under 6 MB) containing the scripts, model,
notebook, and docs, but not `.venv/`, `__pycache__/`, recorded CSVs, or trained
models. Recipients extract it and follow the setup steps above.

## Tuning

- **False positives:** raise `--threshold` (e.g. `0.85`) or record more `idle`
  samples.
- **Missed gestures:** lower `--threshold` slightly and make each gesture more
  distinct during recording.
- **Repeated triggers:** increase `--cooldown`.
- **Low accuracy:** check the confusion matrix; usually the fix is more samples
  per class and more variation in hand position.

## Troubleshooting

- **`hand_landmarker.task` not found:** the app downloads it automatically on
  first run. If you are offline, place the file in `models/` manually.
- **Camera does not open:** close other apps that may hold the camera (Discord,
  Zoom, OBS, browsers), or try `--camera 1`.
- **Media keys do nothing on Linux:** PyAutoGUI needs X11. On Wayland, log into
  an X11 session or use a backend such as `ydotool`.
- **Media keys do nothing on Windows:** make sure a media app is focused and
  that PyAutoGUI installed correctly; try `python live_control.py --dry-run`
  first to confirm gestures are detected.
- **MediaPipe install fails:** confirm Python is 3.11/3.12, not 3.13+.
