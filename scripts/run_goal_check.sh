#!/usr/bin/env bash
# Stage 3 goal check: msckf_x against OpenVINS on every recording, three varied runs each
# (python -m msckf_gates.stage3_goal_check; the rule is in msckf_gates/goal_rule.py). Takes hours: OpenVINS runs at
# about real time. An interrupted check goes on with --reuse.
#
#   scripts/run_goal_check.sh [OPTION]...

set -euo pipefail

repo=$(cd "$(dirname "$0")/.." && pwd)
python=${PYTHON:-$HOME/.venv/msckf/bin/python}
cd "$repo/python"
exec "$python" -m msckf_gates.stage3_goal_check "$@"
