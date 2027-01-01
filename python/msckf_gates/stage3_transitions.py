"""Stage 3 check: what does a switch of the motion state do to the estimate?

On the simulated runs of msckf_gates.stage3_motion_states, for every kind of switch (still, straight, dynamic): the jump
of the position and orientation error from one image to the next, against the usual step while the filter stays in one
state; the velocity error just before, at and 1 s after the switch; and the position NEES 1 s before and after. A smooth
switch has steps like the usual ones, and errors and NEES that do not grow. Reported, no pass or fail.

  python -m msckf_gates.stage3_transitions
"""

import argparse
import itertools
from pathlib import Path

import numpy as np

from msckf_gates.common import fnum, gate_out, read_csv
from msckf_gates.motion_states import DYNAMIC, STILL, STRAIGHT, switch_images
from msckf_gates.stage3_motion_states import SIMULATED, chosen_states

STATES = (DYNAMIC, STRAIGHT, STILL)
IMAGES_PER_S = 20
Run = dict[str, np.ndarray]  # by column of epochs.csv, and "state" and "step" (m, of the position error's vector)


def read_run(folder: Path) -> Run:
    path, epochs = read_csv(folder / "trajectory.csv"), read_csv(folder / "epochs.csv")
    if len(path) != len(epochs):
        raise ValueError(f"{folder}: {len(path)} and {len(epochs)} images")
    run = {c: np.array([fnum(r[c]) for r in epochs]) for c in ("vel_err_mps", "rot_err_deg", "nees_pos")}
    error = np.array([[fnum(r[f"{a}_est"]) - fnum(r[a]) for a in "xyz"] for r in path])
    run["step"] = np.linalg.norm(np.diff(error, axis=0, prepend=error[:1]), axis=1)
    run["turn"] = np.abs(np.diff(run["rot_err_deg"], prepend=run["rot_err_deg"][:1]))
    run["state"] = chosen_states(path)
    return run


def near(run: Run, column: str, image: int, seconds: float) -> float:
    """The column's median over the half second that starts or ends `seconds` from the image."""
    a = image + round(seconds * IMAGES_PER_S)
    b = a + (IMAGES_PER_S // 2 if seconds > 0 else -(IMAGES_PER_S // 2))
    values = run[column][max(0, min(a, b)) : max(a, b)]
    return float(np.median(values)) if values.size else float("nan")


def switch_row(scenario: str, runs: list[Run], before: str, after: str) -> str | None:
    found = [(r, int(i)) for r in runs for i in switch_images(r["state"], after, before)]
    if not found:
        return None
    usual = np.concatenate([r["step"][1:][r["state"][1:] == r["state"][:-1]] for r in runs])
    steps = np.array([r["step"][i] for r, i in found])
    turns = np.array([r["turn"][i] for r, i in found])
    velocity = [np.nanmedian([near(r, "vel_err_mps", i, s) for r, i in found]) for s in (-0.05, 1.0)]
    nees = [np.nanmean([near(r, "nees_pos", i, s) for r, i in found]) for s in (-1.0, 1.0)]
    return (
        f"| {scenario} | {before} to {after} | {len(found)} | {1e3 * np.median(usual):.1f} / "
        f"{1e3 * np.percentile(usual, 99):.1f} | {1e3 * np.median(steps):.1f} / {1e3 * steps.max():.1f} | "
        f"{turns.max():.3f} | {velocity[0]:.3f} / {velocity[1]:.3f} | {nees[0]:.1f} / {nees[1]:.1f} |"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-from", default="stage3_motion_states", help="gate_out subdirectory")
    args = ap.parse_args()

    out = gate_out("stage3_transitions")
    lines = [
        "# Switches of the motion state",
        "",
        "| Scenario | Switch | Count | Usual step, mm, median / 99 % | Step at the switch, mm, median / worst |"
        " Worst turn, deg | Velocity error, m/s, before / 1 s after | Position NEES, 1 s before / after |",
        "| --- | --- |" + " ---: |" * 6,
    ]
    for scenario in SIMULATED:
        folders = sorted((gate_out(args.runs_from) / scenario).glob("run_*"))
        runs = [read_run(f) for f in folders]
        rows = [switch_row(scenario, runs, a, b) for a, b in itertools.permutations(STATES, 2)] if runs else []
        lines += [r for r in rows if r]
    text = "\n".join([*lines, ""])
    (out / "report.md").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
