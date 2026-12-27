# GP2ASL: Live Sign-to-Text

Graduation project (GP2), Department of Data Science, Princess Sumaya
University for Technology.

A desktop application that watches a signer through a webcam and writes the
recognized American Sign Language (ASL) signs as text, in real time.

## How it works

1. **Capture.** OpenCV reads frames from one webcam, or from two (front and
   side) when a stereo calibration is available.
2. **Landmarks.** MediaPipe finds 46 joints per frame: 21 for each hand plus
   both shoulders and both elbows. Each joint has x, y, z, so one frame becomes
   138 numbers.
3. **Clean-up.** Short tracking gaps (up to 4 frames) are filled, the body is
   centred on the shoulders and scaled by shoulder width, so the signer's
   position and distance from the camera do not matter.
4. **One sign at a time.** A sign starts when a hand appears and ends when the
   hands are gone for 8 frames. The frames in between are one clip.
5. **Recognition.** The clip is cut into 45-frame windows and a bidirectional
   LSTM with attention scores the 31 signs. A sign is shown only if the model
   is confident enough.

The same code builds the model input for training and for the live
application (`src/asl_stereo/preprocessing/windows.py`), so the model sees the
same kind of data in both.

## Supported signs (31)

BATHROOM, BREAD, BUY, BYE, CHANGE, CHEAP, CREDIT CARD, DONT WANT, EXPENSIVE, FIND, GIVE, HELLO, HELP, LOOK FOR, MILK, NO, ONLY ONE, OPEN WALLET, PAY, PLEASE, PRICE, SORRY, THANK YOU, THREE, TOTAL, TWO, WAIT, WANT, WATER, WHERE, YES

## Setup

Requires Python 3.11.

```bash
python -m venv venv311
venv311\Scripts\activate          # Windows
pip install -r requirements.txt
```

The trained model files are included in the weights folder:

- `weights/optimized_model.pt` (INT8, used first when present), or
- `weights/best_model.pth` (FP32).

## Run the application

Run from the project root:

```bash
python main.py
```

How to sign:

1. Keep your upper body in the picture, hands down. The status panel shows
   **Sign Capture: Waiting for hands**.
2. Raise your hands and make **one** sign (**Recording sign**).
3. Lower your hands. The recognized word appears in the text box.

One raise of the hands gives one word. If the hands stay up for a long time
the status shows **Lower your hands**.

Dual-camera mode is switched on in *Settings* and needs a calibration file
(`configs/calibration_params.json`, made with `scripts/calibrate_stereo.py`).
Without it the application runs with one camera.

Live frames are processed in memory only. They are never saved and never
sent anywhere.

## Project layout

| Path | Contents |
|---|---|
| `main.py` | Starts the desktop application |
| `src/ui/` | PyQt5 window, video panels, text box, background worker |
| `src/asl_stereo/capture/` | Camera threads, frame synchronization, drop-rate watchdog |
| `src/asl_stereo/landmarks/` | MediaPipe extraction of the 46 joints |
| `src/asl_stereo/stereo/` | Calibration, triangulation, single-camera fallback |
| `src/asl_stereo/preprocessing/` | Gap filling, smoothing, normalization, sign segmentation, window building |
| `src/asl_stereo/models/` | Classifier, feature alignment, checkpoints, inference |
| `src/asl_stereo/translation/` | Confidence and margin filter |
| `src/asl_stereo/dataset/` | Dataset reading, signer-independent splitting, augmentation |
| `scripts/` | Dataset preparation, training, optimization, diagnostics |
| `configs/` | Class map and a reference copy of the code defaults |
| `tests/` | Unit tests |

## Train a model

The training data is the ASL Citizen dataset (Microsoft Research). Videos
are named `{video_id}-{SIGN}.mp4`, and `data/data.csv` holds
the signer of each video so that no signer appears in both training and test.

```bash
# 1. Videos -> landmark windows
python scripts/preprocess_dataset.py --videos-dir data/raw/videos \
    --output-h5 artifacts/expanded_31/dataset.h5 \
    --class-map-out artifacts/expanded_31/class_map.json

# 2. Train, export the INT8 model and evaluate on the held-out signers
python scripts/train_expanded_31.py --run-dir artifacts/expanded_31
```

A run never overwrites an earlier one: use a new `--run-dir` for each
experiment. To use a trained model, copy its `best_model.pth` or
`optimized_model.pt` into `weights/` and its `class_map.json` into `configs/`.

The smoothing window in `PreprocessingConfig`
(`src/asl_stereo/preprocessing/pipeline.py`) must be the one the deployed
model was trained with. It is 3 for the current model.

## Current model

The dataset contains 919 videos, of which 911 were usable, producing 996 feature windows. The signer-disjoint test set contains 138 videos.

| Metric | Value |
|---|---|
| Test accuracy (per video) | 76.81% (106 of 138) |
| Macro-F1 | 0.7564 |
| Model size | 9.711 MB (FP32), 2.494 MB (INT8) |
| Inference time (INT8, p95) | 3.433 ms |

## Tests and code checks

```bash
pip install ruff
pytest          # unit tests
ruff check .    # code style
```

## Known limitations

- Recognition from a live webcam is less reliable than the test score above.
  The test videos and a webcam differ in frame rate, picture shape and signer.
- There is no "not a sign" class. Any hand movement that passes the confidence
  filter is reported as one of the 31 signs.
- About 30 training videos per sign is a small dataset.

## License

MIT. See `LICENSE`.

