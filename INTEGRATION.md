# GP2ASL integrated candidate — 29 December 2026

## Source and scope

This is a separate integrated working copy, built from the supplied
`GP2-dashboard-integration-1.zip`, compared against the earlier
`GP2-dashboard-integration.zip`. The newer archive includes the Session 2
camera reliability code and tests, as well as additional artifact-integrity
and publication protections. Its class map already has all 31 signs.
No original ZIP, Git branch, or local Windows installation was modified.
The ZIP has no Git metadata; its exact branch and commit are unverified.

### Preserved

- New stale-frame, synchronization, stereo-fusion, preview and side-camera
  recovery code and all 523 supplied test cases, without changing their
  assertions. The original capture/synchronizer and video-widget source
  files from the newer ZIP are unchanged.
- Robust 31-sign FP32 and INT8 files, byte-for-byte as supplied. The INT8
  embedded map matches the deployed 31-sign map exactly. The FP32 checkpoint
  is epoch 51 with 45x138 input and dominant-right alignment. Because it is a
  legacy checkpoint without an embedded map, the strict reader accepts just
  its verified SHA256 together with the exact existing 31-sign map digest.
  The original legacy FP32 hash remains accepted; arbitrary unbound weights
  and reordered maps remain rejected.
- Model architecture, feature ordering, preprocessing smoothing window 3,
  max interpolation gap 4, window length 45, stride 8 and GUI acceptance
  threshold 40% / margin 15%.
- Baseline pair, map and reports in `artifacts/baseline_31/`. Current
  `reports/evaluation_metrics.json` and `reports/quantization_benchmark.json`
  contain the historic robust results. Earlier live and replay evidence is
  in `reports/preintegration/`.

### Integrated changes

- Requested capture 640x480 at 30 FPS, without changing the independent
  60 FPS display refresh. Actual capture FPS depends on camera and driver.
- Six active frames minimum for live gestures; unchanged 8-frame end
  patience and 90-frame maximum. Offline recovery rules are unchanged.
- Calibration and measurement/diagnostic tools request the same 640x480
  capture size. The calibration script requests 30 FPS on both cameras.
- Restored the corrected 919-row metadata (31 classes), replacing the stale
  148-row CSV. Raw ASL Citizen videos and HDF5 dataset are not included.
- Recovered our paired model tests, held-out replay and robust training
  script. Their default comparison baseline points to the archived original
  model. The robust training script binds class maps in future checkpoints
  for compatibility with the stricter loader; it was not retrained here.
- Added nine release regression tests for data, model inference, short
  gestures and capture settings.

Older historical training and architecture-comparison binary artifacts
remain in the original uploaded ZIP rather than duplicating them here.
No previously recorded webcam video or image is included.

## Run on Windows

Extract this ZIP to a new directory. Open a PowerShell terminal at the
directory containing `main.py`. Reuse the original environment, without
changing execution policy. Example (adjust the old path if needed):

```powershell
$old = "C:\Users\nader\Downloads\GP2-dashboard-integration\GP2-dashboard-integration"
$python = "$old\venv311\Scripts\python.exe"
& $python --version
& $python main.py
```

The app should report that it loaded `weights\optimized_model.pt` and opened
the front camera at 640x480. It does not need any training videos to run.
If the environment is already activated, `python main.py` is sufficient.
Use Python 3.11 with the original dependencies (MediaPipe 0.10.14, PyTorch
2.3.0+cpu, PyQt5 5.15.10). Do not replace your existing requirements.

For the complete test suite, the subprocess tests need to import the package
as well as pytest itself. Set the project source path temporarily:

```powershell
$env:PYTHONPATH = "$PWD\src;$PWD"
& $python -m pytest -q
```

Alternatively install the project into a dedicated virtual environment
with `python -m pip install -e . --no-deps` before running pytest.
No actual webcam is necessary for the synthetic/unit tests.

## Live validation (not yet performed on the integrated build)

1. Start in single-camera mode, hands down 30 seconds; check for no false
   translations. Test each sign in isolation, lower hands between attempts.
2. First test NO, BYE, FIND and LOOK FOR, five attempts each. Then HELLO,
   YES, HELP, WAIT, WATER, MILK, BREAD and the remaining vocabulary.
3. The recovered comparison tool runs both models on identical fresh camera
   clips, saving only numeric text:
   ```powershell
   & $python scripts/compare_baseline_robust_live.py --signs NO BYE FIND "LOOK FOR" --repeats 5 --report paired_integrated.txt
   ```
4. Check idle and accidental hand motions, as shortening the minimum can
   introduce false positives. Do not confuse confidence with accuracy.
5. For held-out replay, independently copy the original
   `artifacts/expanded_31_v2/dataset.h5` and the original videos into
   `data/raw/videos`; run `scripts/replay_heldout_signs.py`. It compares the
   HDF5 hash to the training report. Do not regenerate the file or bypass
   this check merely to reproduce the old measurements.
6. For stereo: close the app, connect the two cameras, use the correct
   checkerboard dimensions and measured square size, and run
   `python scripts/calibrate_stereo.py --front-camera 0 --side-camera 1`.
   Use a real checkerboard with the specified inner corners; the default
   is 9x6, 25 mm squares. Inspect the calibration output and actual frame
   resolution; do not reuse any 1280x720 calibration. Enable stereo in
   Settings only after calibration succeeds. Re-test every sign, verify
   side-camera recovery and front-only fallback. Stereo geometry can
   change the model's input distribution; improved camera reliability is
   not evidence of improved stereo sign accuracy.

## Rollback

The original project folder is untouched. If the robust model regresses,
close the integrated app and choose the original model pair **together**:
copy both weights and the class map and matching reports from
`artifacts/baseline_31/` to their respective deployment locations. First
back up the integrated weights and reports. The strict map binding remains
active. The original project itself is the simplest immediate rollback.
Do not push or merge to main until both camera modes and recognition have
been verified.

## Historical (pre-integration) evidence

Original vs robust INT8: 76.81% vs 81.88% on the previously examined
138-video test split; robust validation F1 was worse than original
(0.751153 vs 0.793676). Latest live paired result: 13/20 vs 17/20
correct-and-accepted, both one wrong accepted. FIND still unreliable.
Robust model was selected provisionally for live testing, not solely for
its reused test-set score. Historic INT8 p95: 3.766 ms on the user's PC.

## Integrated verification performed

- Python 3.11.18, Linux headless Qt, torch 2.3.0+cpu, OpenCV 4.9.0,
  NumPy 1.26.4, PyQt5 5.15.10, pytest 8.4.2. MediaPipe 0.10.15 was
  used solely in the test environment because the pinned 0.10.14 wheel
  was unavailable there. The packaged Windows requirements are unchanged.
- Full suite: **531 passed, 1 skipped, 0 failures** in 52.25 seconds. The
  skip is the pre-existing Windows file-sharing retry test. All 48
  supplied Python test files are byte-identical; nine integration cases
  were added. The first run without editable package installation had
  one subprocess import failure that passed after registering the package.
- All four model artifacts loaded and returned finite, normalized
  31-class probabilities. Robust FP32 and INT8 probabilities were
  identical to the old application on generated synthetic clips
  (12, 35, 45 and 80 frames; maximum absolute difference 0.0).
- Fresh synthetic CPU one-thread model-only benchmark: 50 warmups and
  200 iterations per model. Robust INT8 p95 8.171 ms, robust FP32 p95
  13.718 ms, original INT8 p95 9.158 ms. These are local synthetic
  inference measurements, not live Windows or dual-camera performance.
- See `reports/integrated_tests.txt` and
  `reports/integrated_model_smoke_benchmark.json`. Real Windows webcam,
  physical stereo calibration and live recognition still require user tests.
