# GP2ASL — progress record
Updated: 29 December 2026

## Project baseline
Repository: https://github.com/NaddH1/GP2ASL
Real-time ASL recognition using Python 3.11, OpenCV, MediaPipe, PyTorch, a bidirectional LSTM with attention, and INT8 inference. Vocabulary: 24 signs. V3 input: 45 frames, 138 features per frame (46 landmarks × 3 coordinates). Preserve the checkpoint, feature ordering and label mapping.

Previously reported V3 offline results: 72/90 correct, macro-F1 0.7910 versus V1's 0.7825. Every class had at least one correctly recognized test example. Target inference latency: below 80 ms.

## Session 1 — isolated webcam windows
The requested work was to trace capture, landmarks, missing-landmark handling, feature construction, buffering and model input; reproduce invalid-window trials and compare against successful trials. Record captured/usable/rejected frames and window construction reasons. The published base commit for Session 2 was reported as `ce713bffff9014efd7bc0addc8bc59a6e5509c52`. The available conversation does not establish the exact Session 1 patch or its acceptance results; recover these from the repository and original session logs.

## Session 2 — B10 and B19
Reported completed and verified locally on `session2-camera-reliability`, based on the commit above. The reported scope covers stale frames, stereo fusion, preview restoration and side-camera recovery. Exact file-level changes and individual bug-to-fix mapping are not available in this conversation.

| Metric | Before | After |
|---|---:|---:|
| Automated tests passing | 491 | 523 |
| Stale first frames displayed | 1/1 | 0/1 |
| Stale frames accepted for recognition | 1/1 | 0/1 |
| Stale pairs accepted for stereo fusion | 1/1 | 0/1 |
| Failed frame-first preview restorations | 30/30 | 0/30 |
| Successful synthetic recovery trials | 2/6 | 6/6 |
| Default-timing side-camera recovery | No recovery within 3.5 s | 987.89 ms |

All 491 original tests and assertions were reportedly preserved. These figures come from the previous session report, not a fresh test execution. Synthetic recovery evidence is not proof of full live-camera reliability.

## Publication status
On 29 December, the user explicitly authorized pushing Session 2 if it had not already been pushed. A GitHub branch search returned no matching `session2-camera-reliability` branch. The local checkout was unavailable, so no push was performed. The final local commit SHA and working-tree status are unknown. Do not claim publication or merge completion.

## Remaining work
- Recover and publish the actual Session 2 branch from the original checkout; verify the remote SHA.
- Confirm Session 1 evidence and review Session 2 changes and test logs.
- Re-test isolated and continuous webcam recognition for all 24 signs. Previously reported issues: YES unreliable in continuous mode; BYE and FIND unreliable even in isolated mode; some trials lacked valid input windows. Their current status is unverified.
- Investigate remaining failures one issue or compatible group per session. Measure false translations and inference latency against the <80 ms target; preserve V3 baseline and existing tests.

No code changes, test runs or GitHub writes were performed while preparing this record.
