#!/usr/bin/env bash
# Scores msckf_x and the other systems the same way on every dataset and writes the tables in README.md and
# docs/results.md. Reads finished runs; only OpenVIO is run again, once, for its covariance.
#
#   BASELINES=DIR REAL=DIR scripts/run_systems_tables.sh [EuRoC|TUM-VI|UZH-FPV|LaMAria]...
#
# BASELINES: a stage3_baselines output (openvins/, sqrtvins/). REAL: a gate output with stage3_visloc, stage3_openvio
# and, for LaMAria, stage3_travel_lamaria and the *_rectified runs. Ours: stage3_tracker_study_<dataset> in
# MSCKF_GATE_OUT (default gate_out). Default: all four datasets; the
# documents always get all four, from the stored reports. Exits non-zero if any table fails.

set -euo pipefail

repo=$(cd "$(dirname "$0")/.." && pwd)
python=${PYTHON:-$HOME/.venv/msckf/bin/python}
runs=${MSCKF_GATE_OUT:-$repo/gate_out}
: "${BASELINES:?set BASELINES to a stage3_baselines output}" "${REAL:?set REAL to a gate output}"
candidate=ours_skip_lv4_back_epi_landmarks_travel0.5
all=(EuRoC TUM-VI UZH-FPV LaMAria)
[ $# -gt 0 ] || set -- "${all[@]}"

table() {  # TITLE PREFIX OURS SETTING BASELINES SUFFIX
  "$python" -m msckf_gates.stage3_systems_table --title "$1" --prefix "$2" --ours "$3" --setting "$4" \
    --system "OpenVINS=$5/openvins" --system "sqrtVINS=$5/sqrtvins" --system "visloc=$REAL/stage3_visloc$6" \
    --openvio "$REAL/stage3_openvio$6" --workers 3
}

cd "$repo/python"
for title in "$@"; do
  case $title in
    EuRoC) table "$title" euroc_ "$runs/stage3_tracker_study_euroc" $candidate "$BASELINES" "" ;;
    TUM-VI) table "$title" tumvi_ "$runs/stage3_tracker_study_tumvi" $candidate "$BASELINES" "" ;;
    UZH-FPV) table "$title" uzh_ "$runs/stage3_tracker_study_uzh" $candidate "$BASELINES" "" ;;
    LaMAria)
      table "$title" lamaria_rectified_ "$REAL/stage3_travel_lamaria" candidate_travel \
        "$REAL/stage3_baselines_rectified" _rectified
      ;;
    *) echo "unknown dataset $title" >&2; exit 2 ;;
  esac
done
"$python" -m msckf_gates.stage3_systems_docs "${all[@]}"
