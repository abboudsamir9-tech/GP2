# AGENTS.md - ASL Stereo Recognition Pipeline

## Core Architecture & Contracts
- Landmarks: Exactly 46 joints (21 per hand, 4 upper-body pose joints: shoulders & elbows). Discard all face mesh and lower-body joints.
- Features: 138-dimensional float32 vector per frame (46 × 3).
- Preprocessing: Translate origin to mid-shoulder (0, 0, 0) and scale by inter-shoulder Euclidean distance.
- Model input: windows of shape (1, 45, 138); clips longer than 45 frames are cut with stride 8. `asl_stereo.preprocessing.windows` builds them for both dataset preparation and the live app.
- Live segmentation: `GestureSegmenter` returns one clip per sign (hands appear -> sign starts, hands gone for 8 frames -> sign ends). Do not classify partial signs.
- Camera Backend: Windows requires `cv2.CAP_DSHOW` and a 5.0s warmup timeout. Support single-camera fallback when only 1 webcam is connected.
- Privacy: All frames processed in volatile RAM only; never write raw video frames to disk.

## Environment
- Python 3.11 (`venv311`)
- PyTorch: CPU-only (`torch==2.3.0+cpu`)
- Dependencies: `numpy<2.0.0,>=1.26.0`, `mediapipe==0.10.14`, `PyQt5==5.15.10`. MediaPipe 0.10.14 preserves the identical strict 46-joint extraction contract while avoiding the documented Windows C++ DLL initialization crash (`_framework_bindings`) observed with 0.10.21.
