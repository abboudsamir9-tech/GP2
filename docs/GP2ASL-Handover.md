# GP2ASL handover

Branch `robust-model-integration` in [abboudsamir9-tech/GP2](https://github.com/abboudsamir9-tech/GP2).

## Published changes

- The dashboard starts at 75% confidence on each launch. Settings → Apply updates confidence in the running worker. The margin is 15%. Camera settings retain their existing restart behavior.
- `python main.py --diagnostics` enables an opt-in front-camera attempt review. It records stage outcomes, aggregate hand and tracking counts, window recovery, top-two scores, gate decisions and ticker delivery in local diagnostic reports. The fixed diagnostic settings follow the current launch defaults.
- `python scripts/compare_hand_retention.py` compares the existing preprocessing with an isolated experimental supporting-hand policy using synthetic observations. The optional paired capture mode retains completed clips in RAM for offline comparison. Synthetic results showed that the policy can also retain sustained false detections. Production inference continues to use the existing retention rule.
- The deployed model files, class order, landmark contract, window size, stride and margin are preserved. The benchmark CLI retains its historical 40% default.

### Changed files

| Area | Paths |
| --- | --- |
| App and documentation | `main.py`, `README.md`, `configs/model.yaml`, `docs/GP2ASL-Handover.md` |
| Diagnostics | `src/ui/dashboard.py`, `src/ui/attempt_diagnostics.py`, `src/asl_stereo/preprocessing/gesture_segmenter.py`, `src/asl_stereo/preprocessing/windows.py` |
| Experiments | `scripts/compare_hand_retention.py`, `scripts/benchmark_occlusion.py` |
| Tests | `tests/unit/test_attempt_diagnostics.py`, `tests/unit/test_hand_retention.py`, `tests/unit/test_dashboard_controls.py`, `tests/unit/test_gui_pipeline.py`, `tests/unit/test_recognition_performance.py` |

## Outstanding issues

| Symptom | Existing evidence | Next investigation |
| --- | --- | --- |
| HELP confused with CREDIT CARD or BREAD | Archived robust HELP top-ranked accuracy was 0/5 on validation and 2/6 on test. The three HELP → CREDIT CARD replay errors retained bilateral features after alignment. Prior fine-tuning recovered zero correctly accepted validation HELP clips at the historical gate. | Separate wrong top-ranked labels from correct labels rejected at 75%. Compare paired clips with both hands retained. |
| Supporting hand disappears | A prior HELP attempt lost its weaker hand track during preprocessing. Another failed with both hands retained. | Inspect hand counts before and after filtering, handedness stability and alignment. Evaluate the isolated retention policy on paired attempts. |
| No output | Tracking loss, incomplete gestures, window rejection and confidence rejection can all prevent an append. | Trace the attempt through each stage and identify the first blocking stage. |
| Other confusions | EXPENSIVE → DONT WANT recurred on the archived splits. BREAD and GIVE improved in the robust archive comparison. | Report correct accepted, wrong accepted and rejected outcomes by sign. |
| Additional data | No newly screened clips were approved for a signer-disjoint split. | Obtain qualified linguistic review and documented signer independence before training. |

## Verification and demo

Publication verification in Python 3.11, CPU PyTorch 2.3.0 and installed
MediaPipe 0.10.21 (the repository specifies 0.10.14): **168 focused tests
passed and 899 full-suite tests passed**, with one PyTorch deprecation
warning. The initial full run encountered a subprocess import error.
Setting `PYTHONPATH` to the checkout's `src` directory resolved it,
and the complete rerun passed. Tests used Qt's offscreen platform.

The local Session 10 checks verified one append per accepted completed sign, rejection without an append, and repeated identical signs after separate completed gestures. The 75% offline replay reproduced **HELLO HELLO THANK YOU DONT WANT**. These checks cover archived inference and text delivery with synthetic completion boundaries. Physical capture and live recognition were outside their scope.

The project demonstrates isolated ASL sign recognition with text output. The archived comparisons are preliminary and do not establish performance on previously unseen signers.

## Local-only references

The ignored local directories `diagnostics/session-05/`, `diagnostics/session-07/`, `diagnostics/session-09b/`, `diagnostics/session-10/` and `diagnostics/confidence-75/` contain earlier reports and replay tools. When the authorized local dataset and playback runner are available, the offline playback command from the project root is:

```powershell
.\venv311\Scripts\python.exe -B diagnostics/session-10/playback.py --model robust --confidence 0.75 --show
```

These local resources are outside this publication. Keep research data, recordings, annotations, participant mappings, local reports, calibration, environment overrides and experimental weights private.

## Next owner checklist

1. Recalculate archived acceptance at 75% confidence and 15% margin, including correct top-ranked labels that are rejected.
2. Resolve the pending qualified data reviews and establish signer-disjoint training and evaluation before preparing experimental data.
3. Run the paired supporting-hand retention pilot when authorized signing is available. Require better correct acceptance and regression checks before changing production inference.
