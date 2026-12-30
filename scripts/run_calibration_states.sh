#!/usr/bin/env bash
# What our filter makes of the camera calibration, with the image center fixed and estimated
# (python -m msckf_gates.stage3_calibration_states). Repeats the stored runs of the tracker study: about 20 minutes for
# all recordings.
#
#   [SETTING=LABEL] scripts/run_calibration_states.sh [GROUP]...
#
# SETTING: of the tracker study, default our best.
#
# GROUP: prefix of recordings with one camera calibration, default all of EuRoC, TUM-VI and UZH-FPV.

set -euo pipefail

repo=$(cd "$(dirname "$0")/.." && pwd)
python=${PYTHON:-$HOME/.venv/msckf/bin/python}
runs=${MSCKF_GATE_OUT:-$repo/gate_out}/stage3_tracker_study
[ $# -gt 0 ] || set -- euroc tumvi uzh_indoor_45 uzh_indoor_forward uzh_outdoor_45 uzh_outdoor_forward

cd "$repo/python"
"$python" -m msckf_gates.stage3_calibration_states --ours "${runs}_euroc" "${runs}_tumvi" "${runs}_uzh" \
  --setting "${SETTING:-ours_skip_lv4_back_epi_landmarks_travel0.5}" --group "$@"
