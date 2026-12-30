# Stereo calibration

Projection matrices are generated offline by `scripts/calibrate_stereo.py` and
must have shape `(3, 4)`. Calibration artifacts are intentionally excluded from
source control. The default physical JSON `configs/calibration_params.json`
and files under `calibration/` (except this README) are ignored in every
checkout. Keep custom calibration exports in those ignored directories or
outside the repository. The calibration tool checks project-local JSON destinations
and stages both generated files together. The public YAML settings and canonical class map
remain versioned. Generate calibration independently for each camera pair;
never reuse another machine's measured parameters. Git ignore rules apply to
untracked files and routine staging; they do not remove previously tracked
content or prevent deliberate force-add.

