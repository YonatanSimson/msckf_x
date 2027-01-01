"""Stage 3 gate, simulation: MSCKF consistency and calibration convergence.

Runs tools/msckf_sim_eval (Monte Carlo over IMU noise, pixel noise and the
initial error; every run shares the trajectory) per scenario: with msckf_run's
defaults (gated: landmarks, FEJ once settled), with FEJ from the start and no
landmarks, and without FEJ, with and without landmarks (all reported). Gated scenarios match the
priority datasets (user, 2026-10-11): handheld (TUM-VI, EuRoC) and
fast_rotation (UZH-FPV). The cart is reported only (overconfident after its
first 10 s, see docs/progress.md), and so is figure8, which passes the same
places every 20 s: the drift that loop closures have to remove. Plan, Stage 3 metrics:

- Consistency (gated): the Monte Carlo average NEES of orientation and of
  position (3 dof each) inside the chi-square 95 % band for the number of runs
  in at least MIN_INSIDE of the epochs. The band is for one epoch's average;
  the run-long mean averages far more (correlated) samples, so checking it
  against the same band would pass a filter that is off at every epoch.
- Calibration convergence (gated): RMSE over runs of the final extrinsic
  rotation and time-offset errors, < 0.1 deg, < 0.5 ms.
- Camera position in the IMU frame (gated): honest, its NEES inside the band
  like the pose's, and at most MAX_EXT_POS_SHARE of the error it started with.
  Until 2026-12-30 its error had to be < 1 mm. How well it can be known depends
  on the motion (handheld: 2.2 mm), so the filter's own claim is the measure.
- Start: the true state with drawn errors; the cart and figure8 from static
  initialization, as a real device at rest (since 2026-12-30).
- Reported: run-long mean NEES and when it leaves the band, final position error RMSE and
  drift (% of path length), per-image filter time.
"""

import argparse
import itertools
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from msckf_gates.common import DEFAULT_FILTER, FEJ_ONLY, GateReport, fnum, gate_out, nees_band, read_csv, run, tool

DEFAULTS = "defaults"
VARIANTS: dict[str, tuple[str, ...]] = {
    DEFAULTS: DEFAULT_FILTER,
    "FEJ": FEJ_ONLY,
    "no FEJ": ("--no-fej",),
    "landmarks no FEJ": ("--landmarks", "50", "--no-fej"),
}
START: dict[str, tuple[str, ...]] = {"cart": ("--static-start",), "figure8": ("--static-start",)}  # both rest first
Variant = tuple[str, str]  # scenario, key of VARIANTS
GATED = ["handheld", "fast_rotation"]
REPORTED = ["cart", "figure8"]
MAX_EXT_ROT_DEG = 0.1
MAX_EXT_POS_SHARE = 0.5
MAX_TD_MS = 0.5
RUNS_PER_PART = 5
MIN_RUN_SHARE = 0.99  # shortest run / longest
SMOOTHING_S = 1.0
MIN_INSIDE = 90.0  # % of epochs; 95 % for independent epochs, some slack for correlation


def load(paths: list[Path], expected_runs: int) -> tuple[Callable[[str], np.ndarray], int]:
    """Every run shares the trajectory, so all cover it to within a frame or
    two; one that stopped early would cut every run short."""
    rows = [row for path in paths for row in read_csv(path)]
    runs = sorted({int(r["run"]) for r in rows})
    by_run = {k: [r for r in rows if int(r["run"]) == k] for k in runs}
    lengths = [len(v) for v in by_run.values()]
    n = min(lengths, default=0)
    if len(runs) != expected_runs or n < MIN_RUN_SHARE * max(lengths):
        raise ValueError(
            f"{paths[0].parents[1]}: {len(runs)} of {expected_runs} runs, epochs per run {n}-{max(lengths, default=0)}"
        )

    def col(name):  # runs x epochs
        return np.array([[fnum(r[name]) for r in by_run[k][:n]] for k in runs])

    return col, len(runs)


def overconfident_from(t: np.ndarray, nees: np.ndarray, limit: float) -> float:
    """First time (s) from which SMOOTHING_S of images average above the limit; inf when none do."""
    n = max(1, int(np.searchsorted(t, t[0] + SMOOTHING_S)))
    above = np.flatnonzero(np.convolve(nees, np.ones(n) / n, mode="valid") > limit)
    return float(t[above[0]]) if above.size else float("inf")


def evaluate(report, label, col, runs, gated):
    lo, hi = nees_band(runs, 3)
    for kind, what in (("ori", "orientation"), ("pos", "position"), ("ext_pos", "camera position")):
        avg = col(f"nees_{kind}").mean(axis=0)  # Monte Carlo average per epoch
        inside = np.mean((avg >= lo) & (avg <= hi)) * 100
        name = f"{label}: mean {what} NEES (3 dof, {runs} runs)"
        if gated:
            report.check(name + f", epochs inside band [{lo:.2f}, {hi:.2f}]", inside, ">=", MIN_INSIDE, "%")
        else:
            report.note(f"{name}: epochs inside band [{lo:.2f}, {hi:.2f}] {inside:.0f} %")
        onset = overconfident_from(col("t")[0] - col("t")[0, 0], avg, hi)
        report.note(f"{name}: run-long mean {avg.mean():.2f}, above the band from {onset:.1f} s after the start")
    pos = col("pos_err_m")[:, -1]
    rot = col("rot_err_deg")[:, -1]
    report.note(
        f"{label}: final error RMSE over runs: position {np.sqrt(np.mean(pos**2)):.3f} m "
        f"(median {np.median(pos):.3f}, worst {pos.max():.3f}), "
        f"rotation {np.sqrt(np.mean(rot**2)):.3f} deg; per-image time median "
        f"{np.median(col('time_ms')):.2f} ms, p99 {np.percentile(col('time_ms'), 99):.2f} ms"
    )


def part_cmd(args: argparse.Namespace, variant: Variant, first_run: int, d: Path) -> list:
    """msckf_sim_eval command line for some of a variant's runs."""
    scenario, key = variant
    runs = min(RUNS_PER_PART, args.runs - first_run + 1)
    cmd = [tool("msckf_sim_eval"), "--scenario", scenario, "--runs", runs, "--first-run", first_run,
           "--duration", args.duration, *VARIANTS[key], *START.get(scenario, ()), "--out", d]  # fmt: skip
    if args.min_parallax is not None:
        cmd += ["--min-parallax", args.min_parallax]
    if args.clones is not None:
        cmd += ["--clones", args.clones]
    return cmd


def simulate(args: argparse.Namespace, variants: list[Variant], out: Path) -> dict[Variant, list[Path]]:
    """Runs all variants in parts; returns their epochs.csv files."""
    parts: dict[Variant, list[Path]] = {v: [] for v in variants}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        jobs = []
        for v, first in itertools.product(variants, range(1, args.runs + 1, RUNS_PER_PART)):
            d = out / f"{v[0]}_{v[1].replace(' ', '')}" / f"from_{first}"
            d.mkdir(parents=True, exist_ok=True)
            parts[v].append(d / "epochs.csv")
            jobs.append(ex.submit(run, part_cmd(args, v, first, d), d / "run.log"))
        for j in jobs:
            j.result()
    return parts


def check_calibration(report: GateReport, sc: str, col: Callable[[str], np.ndarray]) -> None:
    def rmse(name: str, epoch: int) -> float:
        return float(np.sqrt(np.mean(col(name)[:, epoch] ** 2)))

    report.check(f"{sc}: final extrinsic rotation error RMSE", rmse("ext_rot_err_deg", -1), "<", MAX_EXT_ROT_DEG, "deg")
    share = rmse("ext_pos_err_m", -1) / rmse("ext_pos_err_m", 0)
    report.check(f"{sc}: camera position error, last over first image", share, "<=", MAX_EXT_POS_SHARE)
    report.note(f"{sc}: final camera position error RMSE {1e3 * rmse('ext_pos_err_m', -1):.2f} mm")
    report.check(f"{sc}: final time-offset error RMSE", rmse("td_err_ms", -1), "<", MAX_TD_MS, "ms")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--scenarios", nargs="*", default=GATED)
    ap.add_argument("--reported", nargs="*", default=REPORTED)
    ap.add_argument("--min-parallax", type=float, help="deg, overrides the filter's parallax gate (diagnosis)")
    ap.add_argument("--clones", type=int, help="overrides the filter's window size max_clones (diagnosis)")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out", default="stage3_sim", help="gate_out subdirectory")
    args = ap.parse_args()

    out = gate_out(args.out)
    report = GateReport("Stage 3: MSCKF on simulation")
    scenarios = list(dict.fromkeys(args.scenarios + args.reported))  # a scenario in both lists runs once
    variants = list(itertools.product(scenarios, VARIANTS))
    parts = simulate(args, variants, out)
    for sc, key in variants:
        gated = sc in args.scenarios and key == DEFAULTS
        col, runs = load(parts[sc, key], args.runs)
        evaluate(report, f"{sc}, {key}", col, runs, gated=gated)
        if gated:
            check_calibration(report, sc, col)
    return report.finish(out)


if __name__ == "__main__":
    raise SystemExit(main())
