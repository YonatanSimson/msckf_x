#!/usr/bin/env bash
# Clock offset to the ground truth, in ms, of msckf_x, OpenVINS and OpenVIO on every flight of UZH-FPV
# (python/time_offset.py). An offset that all three share is the ground truth's.
#
#   BASELINES=DIR REAL=DIR scripts/run_time_offsets.sh
#
# The variables are those of run_systems_tables.sh.

set -euo pipefail

repo=$(cd "$(dirname "$0")/.." && pwd)
export repo python=${PYTHON:-$HOME/.venv/msckf/bin/python}
export runs=${MSCKF_GATE_OUT:-$repo/gate_out}/stage3_tracker_study_uzh
export run=ours_skip_lv4_back_epi_landmarks_travel0.5_1
export BASELINES=${BASELINES:?set BASELINES to a stage3_baselines output} REAL=${REAL:?set REAL to a gate output}

offsets() {  # SEQUENCE
  local gt
  gt=$(head -1 "$runs/$1_${run}_eval.log" | grep -oP -- '--gt \K\S+')
  "$python" "$repo/python/time_offset.py" --gt "$gt" "$runs/$1_$run/est.txt" "$BASELINES/openvins/$1/est.txt" \
    "$REAL/stage3_openvio/$1/est.txt" | awk -v name="$1" '{ms = ms " | " $1} END {print "| " name ms " |"}'
}
export -f offsets

printf '| Flight | msckf_x | OpenVINS | OpenVIO |\n| --- | ---: | ---: | ---: |\n'
find "$runs" -maxdepth 1 -type d -name "uzh_*_$run" -printf '%f\n' | sed "s/_$run\$//" \
  | xargs -P 5 -I{} bash -euo pipefail -c 'offsets {}' | sort
