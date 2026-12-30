#!/usr/bin/env bash
# Is UZH-FPV's camera calibration off? Our filter with the changes OpenVINS made on other flights of the same rig
# (python -m msckf_gates.stage3_intrinsics_study). Takes a few minutes.
#
#   BASELINES=DIR scripts/run_intrinsics_study.sh [RIG]...
#
# BASELINES: a stage3_baselines output (openvins/ with run.log). RIG: sequence prefix, default all three with several
# flights.

set -euo pipefail

repo=$(cd "$(dirname "$0")/.." && pwd)
python=${PYTHON:-$HOME/.venv/msckf/bin/python}
: "${BASELINES:?set BASELINES to a stage3_baselines output}"
[ $# -gt 0 ] || set -- uzh_indoor_45 uzh_indoor_forward uzh_outdoor_forward

cd "$repo/python"
"$python" -m msckf_gates.stage3_intrinsics_study --ours "${MSCKF_GATE_OUT:-$repo/gate_out}/stage3_tracker_study_uzh" \
  --setting ours_skip_lv4_back_epi_landmarks_travel0.5 --openvins "$BASELINES/openvins" --rig "$@"
