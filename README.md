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

The app starts with a 75% confidence threshold and a 15% top-two margin.
Adjust confidence in **Settings** and click **Apply** to use the new value
immediately. A confidence-only adjustment keeps the running camera and model
active. Closing and relaunching the app restores 75%.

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

Normal translation text stays in the session's ticker and last-detection display.
Clear removes both text displays and resets ticker deduplication. Default
operational logs report timing, confidence, rejection reasons and event status
without printing predicted words or the transcript. Standalone diagnostic
scripts intentionally display labeled test results. Store their generated
reports in ignored `diagnostics/` or outside the repository, and avoid
redirecting their output into shared logs. Explicit offline CSV landmark audits
belong in ignored `data/processed/`. Historical evaluation reports are retained
as experiment evidence.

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

A run uses a fresh output location. Offline training and optimization refuse
the deployed weights, class map and shared evaluation/benchmark reports as
output destinations. The compact trainer requires an explicit offline
`--output-weights` path and reads signer membership from `--membership-report`.
Its related outputs are published after successful evaluation and export.
For example:

```powershell
python scripts/train_classifier.py --dataset-h5 artifacts/dataset.h5 --output-weights artifacts/my_run/best_model.pth
```

To deploy a new experiment, explicitly install the verified matching FP32,
INT8 and class-map artifacts together while the application is stopped.

### Recover an interrupted offline publication

1. Stop writers and readers of the affected offline outputs. Preserve a copy
   of the entire affected set, including hidden files in every output directory.
   Keep the original paths in place. Use one local account and the same system
   temporary directory for all cooperating processes.
2. Inspect the hidden `.<destination>.gp2-txn` files. The second line is JSON.
   Secondary records identify the coordinator. Its `paths` array lists the
   original absolute destinations in order. Check them against your intended
   offline run. Never supply untrusted paths or deployed model files.
3. From the project root run the recovery utility with **all** those destinations
   in order. For example, for compact preprocessing use

   ```powershell
   python src/asl_stereo/artifact_io.py artifacts/my_run/class_map.json artifacts/my_run/dataset.h5
   ```

   The utility verifies the record and file hashes. During preparation it keeps
   the originals. During incomplete publication it restores the originals and
   removes newly installed files that were previously absent. After commit it
   keeps the new generation and finishes cleanup. You can repeat the command
   after interruption. A successful second run reports `no pending transaction`.
4. If a record is corrupt, a required backup is missing, or a hash differs,
   keep the complete set isolated. Restore damaged evidence only from a known
   matching independent copy and retry, or rebuild in a separate run directory.
   Never restore a loose `.backup`, promote a `.partial` or `.tmp`, or delete a
   transaction record to bypass a safety check. Preserve the test-start marker.
   Orphan temporary files from before the first record can be archived after
   confirming that the writer stopped and no transaction references them.

### Reading a dataset or model

Project readers share per-path locks during validation and use. A conflicting
publication or pending recovery stops the operation. Retry after the writer
finishes or recover the entire set as above. Use the same local temporary
directory for all processes. Independent tools opening files directly can
observe intermediate versions. These guarantees cover cooperating local
processes and assume working file locks and atomic same-directory renames.

Compact HDF5 requires an embedded `class_map` (index to gloss). Partitioned
HDF5 requires `class_mapping` (gloss to index). Class IDs must be integers in
range. JSON maps may use canonical decimal keys or ordered lists. A changed
gloss at any index invalidates the pairing. Regenerate legacy datasets missing
the binding from authoritative labelled sources. Keep the vocabulary supplied
by the run when moving its files.

Inference and optimization require the model's embedded vocabulary. The
two verified legacy FP32 files (original and robust) have separate exact
checkpoint hash bindings to the same ordered 31-sign vocabulary. Other unbound weights can only be inspected
or restored for tensor checks with `restore_only=True` on the inference
engine. Prediction is disabled in that mode. Historical feature audits without
a dataset digest and class order must be regenerated to accompany a new
comparison. The default unbound audit is skipped with a message.

The smoothing window in `PreprocessingConfig`
(`src/asl_stereo/preprocessing/pipeline.py`) must be the one the deployed
model was trained with. It is 3 for the current model.

## Current model

The dataset contains 919 videos, of which 911 were usable, producing 996 feature windows. The signer-disjoint test set contains 138 videos.

| Metric | Value |
|---|---|
| Test accuracy (per video) | 81.88% (113 of 138) |
| Macro-F1 | 0.8150 |
| Model size | 9.711 MB (FP32), 2.494 MB (INT8) |
| Inference time (INT8, p95) | 3.766 ms |

These are historical results for the robust weights, not a new evaluation of
the integrated camera system. The test split was previously examined; the
original model performed better on validation. The latest paired live trial
favored robust (17/20 correctly accepted versus 13/20); FIND remains weak.
The live capture request is 640x480 at 30 FPS (actual around 20 FPS in prior
tests), with a six-active-frame gesture minimum and eight-frame end patience.
Recalibrate both physical cameras at this resolution before enabling stereo.
See INTEGRATION.md for verification and rollback instructions.

## Tests and code checks

```bash
pip install ruff
python -m pip install -e . --no-deps  # subprocess tests must also find the package
python -m pytest -q    # unit tests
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

