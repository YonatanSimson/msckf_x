"""Study: does the filter's start work wherever a survey cart may switch it on?

Runs the start of msckf_run (initializeDynamic: finds out by itself whether the
device moves; the window grows from 0.5 to 5 s until a solution passes) at many
points of the simulated survey, with the cart's 150 degree fisheye. The bias
prior is off by 0.01 rad/s and 0.1 m/s^2 (sigma), as when nothing is known of
the IMU but its make. The results are split by what the cart does at the start:
at rest, on a pass, or in a U-turn. Reported, no pass or fail.
"""

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from msckf_gates.common import fnum, gate_out, read_csv, run, tool

GYRO_BIAS_ERROR = 0.01  # rad/s
ACC_BIAS_ERROR = 0.1  # m/s^2
BIAS_CLAIM = 0.1  # rad/s and m/s^2, as msckf_run claims for unknown biases
LANDMARK_DENSITY = 0.73  # as stage3_sim_landmarks
SEGMENT_S = 4.7  # between starts; at 5 s all would fall on the same phase of the 0.6 Hz pushes
AT_REST_MPS, IN_TURN_MPS = 0.02, 0.6  # speed below which the cart rests, or slows for a turn
WRONG = 0.2  # of the true speed
MOTIONS = ("at rest", "in or near a U-turn", "on a pass")
Rows = list[dict[str, str]]


def motion(row: dict[str, str]) -> str:
    speed = fnum(row["velocity_norm"])
    return MOTIONS[0] if speed < AT_REST_MPS else MOTIONS[1] if speed < IN_TURN_MPS else MOTIONS[2]


def simulate(args: argparse.Namespace, out: Path) -> Rows:
    """All starts of all drives, one process per group of seeds."""
    command = [tool("dynamic_init_eval"), "sim", "--scenario", "survey", "--landmark-density", LANDMARK_DENSITY]
    command += ["--sim-gyro-bias-error", GYRO_BIAS_ERROR, "--sim-acc-bias-error", ACC_BIAS_ERROR]
    command += ["--gyro-bias-sigma", BIAS_CLAIM, "--acc-bias-sigma", BIAS_CLAIM]
    command += ["--min-window", args.min_window, "--segment", SEGMENT_S, "--windows", "0.5", "--seeds", 1]
    folders = [out / f"seed_{seed}" for seed in range(1, args.seeds + 1)]
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        jobs = []
        for seed, folder in enumerate(folders, start=1):
            folder.mkdir(parents=True, exist_ok=True)
            jobs.append(executor.submit(run, [*command, "--first-seed", seed, "--out", folder], folder / "run.log"))
        for job in jobs:
            job.result()
    return [row for folder in folders for row in read_csv(folder / "runs.csv") if row["method"] == "retry"]


def rms(rows: Rows, column: str) -> float:
    values = np.array([fnum(r[column]) for r in rows])
    values = values[np.isfinite(values)]
    return float(np.sqrt(np.mean(values**2))) if len(values) else float("nan")


def wrong_share(rows: Rows) -> float:
    """Percentage whose speed is off by more than WRONG of the true one; those at rest cannot be."""
    moving = [r for r in rows if fnum(r["velocity_norm"]) >= AT_REST_MPS]
    wrong = [fnum(r["velocity_err"]) > WRONG * fnum(r["velocity_norm"]) for r in moving]
    return 100 * float(np.mean(wrong)) if wrong else 0.0


def table_row(name: str, rows: Rows) -> str:
    started = [r for r in rows if r["ok"] == "1"]
    if not started:
        return f"| {name} | {len(rows)} | 0 % |" + " - |" * 7
    seconds = np.array([fnum(r["window"]) for r in started])
    speed_errors = np.array([fnum(r["velocity_err"]) for r in started])
    nees = np.array([fnum(r["velocity_nees"]) for r in started])
    return (
        f"| {name} | {len(rows)} | {100 * len(started) / len(rows):.0f} % | {np.median(seconds):.2f} | "
        f"{np.percentile(seconds, 90):.2f} | {rms(started, 'gravity_err_deg'):.2f} | "
        f"{np.median(speed_errors):.3f} | {speed_errors.max():.2f} | {wrong_share(started):.0f} % | "
        f"{np.nanmedian(nees):.1f} |"
    )


def report(rows: Rows, args: argparse.Namespace) -> str:
    kinds = collections.Counter((motion(r), r["init"] or f"refused: {r['reason']}") for r in rows)
    by_motion = [(name, [r for r in rows if motion(r) == name]) for name in MOTIONS]
    return "\n".join(
        [
            f"# Starts along the simulated survey, {args.seeds} drives, at least {args.min_window:g} s of data",
            "",
            "Of the starts that succeeded within 5 s: tilt RMSE, median and worst speed error, the share whose speed is"
            " off by more than 20 %, and the median NEES of the speed (2.4 is right).",
            "",
            "| The cart is | Starts | Success | Time (s), median | p90 | Tilt (deg) |"
            " Speed error (m/s) | Worst | Wrong | NEES |",
            "|---|" + "---:|" * 9,
            *(table_row(name, group) for name, group in by_motion if group),
            "",
            "| The cart is | Kind of start | Count |",
            "|---|---|---:|",
            *(f"| {name} | {kind} | {count} |" for (name, kind), count in sorted(kinds.items())),
            "",
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--min-window", type=float, default=0.5, help="s of data a start needs at least")
    args = parser.parse_args()

    out = gate_out(f"stage1b_survey_start_{args.min_window:g}s")
    text = report(simulate(args, out), args)
    (out / "report.md").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
