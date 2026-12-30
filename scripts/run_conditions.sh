#!/usr/bin/env bash
# Drift of msckf_x, OpenVINS, OpenVIO and visloc by condition (python -m msckf_gates.stage3_conditions), on EuRoC,
# TUM-VI and UZH-FPV, over stretches of 5 s and of 20 s, with and without UZH-FPV's indoor 45 degree flights: their
# camera calibration is off (scripts/run_intrinsics_study.sh).
#
#   BASELINES=DIR REAL=DIR scripts/run_conditions.sh
#
# The variables are those of run_systems_tables.sh. Writes stage3_conditions/ in the gate output.

set -euo pipefail

repo=$(cd "$(dirname "$0")/.." && pwd)
python=${PYTHON:-$HOME/.venv/msckf/bin/python}
runs=${MSCKF_GATE_OUT:-$repo/gate_out}/stage3_tracker_study
: "${BASELINES:?set BASELINES to a stage3_baselines output}" "${REAL:?set REAL to a gate output}"

cd "$repo/python"
for seconds in 5 20; do
  for skip in "" uzh_indoor_45; do
    "$python" -m msckf_gates.stage3_conditions --seconds $seconds ${skip:+--skip $skip} \
      --ours "${runs}_euroc" "${runs}_tumvi" "${runs}_uzh" --setting ours_skip_lv4_back_epi_landmarks_travel0.5 \
      --system "OpenVINS=$BASELINES/openvins" --system "OpenVIO=$REAL/stage3_openvio" \
      --system "visloc=$REAL/stage3_visloc"
  done
done
