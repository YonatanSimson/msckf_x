"""Stage 3 check: does the filter switch correctly between standing still, straight travel and other motion?

Compares the state the filter chose for every image with the ground truth (msckf_gates.motion_states), on simulated
drives and on the recorded runs of msckf_gates.stage3_straight_travel. For each of the two special states:

  True      share of the images that are clearly in the state
  Found     share of those the filter puts there; the hysteresis costs the first part of each stay
  Wrong     share of the images clearly not in the state that the filter puts there
  Entry     from the start of a true stay (1.5 s or longer) to the filter's switch, median, and the stays never found
  Exit      how long at a time the filter stays while the motion clearly is another, median and longest
  Switches  of the filter into the state, per minute

Reported, no pass or fail.

  python -m msckf_gates.stage3_motion_states [--sim figure8 survey ...] [--datasets uzh euroc ...]
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from msckf_gates.common import DEFAULT_FILTER, TRAVEL_CONE_DEG, fnum, gate_out, read_csv, run, tool
from msckf_gates.comparison import UZH_SUFFIX
from msckf_gates.motion_states import (
    DYNAMIC,
    STILL,
    STRAIGHT,
    StateScore,
    pooled,
    score,
    true_still,
    true_straight,
    with_truth,
)
from msckf_gates.sequences import Sequence
from msckf_gates.stage3_goal_check import DATASETS, REPEATS, counted_recordings
from msckf_gates.stage3_straight_travel import variant_dir
from start_metrics import Poses, read_euroc_poses

REST = ("--static-start",)
FISHEYE = ("--landmark-density", "0.73")  # as stage3_sim_landmarks
SIMULATED: dict[str, tuple[str, ...]] = {
    "figure8": REST,
    "drone": (*REST, "--landmark-density", "0.6"),
    "survey": (*REST, *FISHEYE),
    "cart": (*REST, *FISHEYE),
    "handheld": (),
    "fast_rotation": (),
}
DURATION_S = {"survey": 120.0, "drone": 224.0}  # some passes; take-off to landing; the others 60 s
PIXEL_NOISE = 0.3  # px. Noise is new in every image, also at rest; at 1 px still points jump by the stop limit, 3 px
RUNS_FROM = "stage3_straight_travel"
STATES = {"straight_travel": true_straight, "zero_velocity": true_still}
TITLES = {"straight_travel": "Straight travel", "zero_velocity": "Standing still"}
Scores = dict[str, StateScore]  # by state
Rows = list[dict[str, str]]


def chosen_states(frames: Rows) -> np.ndarray:
    """The filter's state in every image by name."""

    def name(f: dict[str, str]) -> str:
        return STILL if f["zero_velocity"] == "1" else STRAIGHT if f["straight_travel"] == "1" else DYNAMIC

    return np.array([name(f) for f in frames], dtype=object)


def scores_of(truth: Poses, frames: Rows) -> Scores:
    t = np.array([fnum(f["t"]) for f in frames])
    keep = with_truth(truth, t)
    return {
        state: score(t[keep], judge(truth, t[keep]), np.array([f[state] == "1" for f in frames])[keep])
        for state, judge in STATES.items()
    }


def simulated_truth(rows: Rows) -> Poses:
    """The true poses in a trajectory.csv of msckf_sim_eval."""
    poses = np.array([[fnum(r[c]) for c in ("t", "x", "y", "z", "qx", "qy", "qz", "qw")] for r in rows])
    return Poses(poses[:, 0], poses[:, 1:4], Rotation.from_quat(poses[:, 4:]))


def simulated_run(scenario: str, number: int, cone_deg: float, out: Path) -> Scores:
    """Each run has a path of its own, where the scenario draws one: all but the figure-8."""
    folder = out / scenario / f"run_{number}"
    folder.mkdir(parents=True, exist_ok=True)
    cmd = [tool("msckf_sim_eval"), "--scenario", scenario, *SIMULATED[scenario], *DEFAULT_FILTER, "--trajectory"]
    cmd += [
        "--pixel-noise",
        PIXEL_NOISE,
        "--runs",
        1,
        "--first-run",
        number,
        "--vary-path",
        "--duration",
        DURATION_S.get(scenario, 60.0),
        "--out",
        folder,
    ]
    run([*cmd, "--travel-cone", cone_deg], folder / "run.log")
    rows = read_csv(folder / "trajectory.csv")
    return scores_of(simulated_truth(rows), rows)


def recorded_run(seq: Sequence, variant: str, source: Path) -> Scores:
    frames = read_csv(variant_dir(seq, variant, REPEATS[0], source) / "frames.csv")
    return scores_of(read_euroc_poses(seq.gt), frames)


def percent(part: int, whole: int) -> str:
    return f"{100 * part / whole:.1f}" if whole else "-"


def row(name: str, s: StateScore, minutes: float) -> str:
    found = [d for d in s.delays if np.isfinite(d)]
    entry = f"{np.median(found):.2f}" if found else "-"
    late = [d for d in s.late_exits if d > 0]
    leaving = f"{np.median(s.late_exits):.2f} / {max(late, default=0.0):.2f}" if s.late_exits else "-"
    return (
        f"| {name} | {percent(s.true_images, s.images)} | {percent(s.found, s.true_images)} | "
        f"{percent(s.wrong, s.not_true)} | {entry} | {len(s.delays) - len(found)} of {len(s.delays)} | {leaving} | "
        f"{s.switches / minutes:.1f} |"
    )


def table(state: str, scores: dict[str, tuple[Scores, float]]) -> str:
    """scores: by name, with the minutes they cover."""
    lines = [
        f"### {TITLES[state]}",
        "",
        "| | True, % | Found, % | Wrong, % | Entry, s | Never found | Exit, s, median / longest | Switches a minute |",
        "| --- |" + " ---: |" * 7,
        *(row(name, s[state], minutes) for name, (s, minutes) in scores.items()),
    ]
    return "\n".join([*lines, ""])


def merged(runs: list[Scores]) -> Scores:
    return {state: pooled([r[state] for r in runs]) for state in STATES}


def section(title: str, scores: dict[str, tuple[Scores, float]]) -> str:
    return "\n".join([f"## {title}", "", *(table(state, scores) for state in STATES)])


def simulated(args: argparse.Namespace, out: Path) -> str:
    with ThreadPoolExecutor(args.workers) as executor:
        jobs = {
            s: [executor.submit(simulated_run, s, n, args.cone, out) for n in range(1, args.runs + 1)] for s in args.sim
        }
        minutes = {s: args.runs * DURATION_S.get(s, 60.0) / 60 for s in args.sim}
        scores = {s: (merged([j.result() for j in runs]), minutes[s]) for s, runs in jobs.items()}
    return section(f"Simulation, {args.runs} runs each", scores)


def recorded(dataset: str, seqs: list[Sequence], args: argparse.Namespace) -> str:
    runs = {s.name.removesuffix(UZH_SUFFIX): recorded_run(s, args.variant, gate_out(args.runs_from)) for s in seqs}
    rate = 20.0  # images a second, of all four datasets
    scores = {name: (r, r["zero_velocity"].images / rate / 60) for name, r in runs.items()}
    scores["all"] = (merged(list(runs.values())), sum(minutes for _, minutes in scores.values()))
    return section(f"{dataset}, runs of {args.variant}", scores)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim", nargs="*", choices=SIMULATED, default=list(SIMULATED))
    ap.add_argument("--runs", type=int, default=10, help="simulated, per scenario")
    ap.add_argument(
        "--cone", type=float, default=TRAVEL_CONE_DEG, help="deg ignored in straight travel, simulated; 0: none"
    )
    ap.add_argument("--datasets", nargs="*", choices=DATASETS, default=[])
    ap.add_argument("--variant", default="ignore20", help="of stage3_straight_travel")
    ap.add_argument("--runs-from", default=RUNS_FROM, help="gate_out subdirectory of the recorded runs")
    ap.add_argument("--only", default="", help="recordings whose name contains this")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="stage3_motion_states", help="gate_out subdirectory")
    args = ap.parse_args()

    out = gate_out(args.out)
    sections = [simulated(args, out)] if args.sim else []
    chosen = counted_recordings(args) if args.datasets else {}
    sections += [recorded(d, seqs, args) for d, seqs in chosen.items()]
    text = "\n".join(["# Motion states against the ground truth", "", *sections])
    (out / "report.md").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
