"""Stage 1b study: what a cold start (no prior bias calibration) costs the
dynamic initialization, and which part of it.

Runs the retry pipeline (tools/dynamic_init_eval) from a start every --segment
seconds on the EuRoC sequences, with both prior biases from the ground truth,
only one of them, or none, and with none under wider bias priors. Reports per
variant the success rate, the time to init, the RMSE of gravity and velocity,
the RMS of the claimed velocity sigma, and the velocity NEES (3 dof: 3 when
consistent) with its share above the 99 % quantile. A study: its one check is
that every variant initialized somewhere.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from msckf_gates import sequences
from msckf_gates.common import GateReport, fnum, gate_out, large_data_dir, read_csv, run, tool
from msckf_gates.sequences import Sequence

CHI2_99_3DOF = 11.34
VARIANTS: dict[str, list[str]] = {
    "both gt": ["--bias", "gt"],
    "gyro gt, acc zero": ["--bias", "gyro-gt"],
    "gyro zero, acc gt": ["--bias", "acc-gt"],
    "both zero": ["--bias", "zero"],
    "both zero, gyro sigma 0.1": ["--bias", "zero", "--gyro-bias-sigma", "0.1"],
    "both zero, gyro sigma 0.1, acc sigma 0.2": ["--bias", "zero", "--gyro-bias-sigma", "0.1",
                                                 "--acc-bias-sigma", "0.2"],  # fmt: skip
}


def run_variant(seq: Sequence, name: str, segment: float, out: Path) -> list[dict[str, str]]:
    """The retry rows of one sequence."""
    d = out / f"{seq.name}_{name.replace(', ', '_').replace(' ', '-')}"
    run([tool("dynamic_init_eval"), "euroc", *seq.cam, "--gt", seq.gt, "--tracks", sequences.tracks_csv(seq),
         "--imu-yaml", seq.imu_yaml, *sequences.REAL_NOISE, "--segment", segment, "--windows", "0.5",
         *VARIANTS[name], "--out", d], log=f"{d}.log")  # fmt: skip
    return [r for r in read_csv(d / "runs.csv") if r["method"] == "retry"]


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else float("nan")


def record_variant(report: GateReport, name: str, rows: list[dict[str, str]]) -> None:
    done = [r for r in rows if r["ok"] == "1"]
    moving = [r for r in done if r["init"] == "dynamic"]
    report.check(f"{name}: initializations", len(done), ">=", 1)
    for kind, chosen in (("all", done), ("dynamic", moving)):
        column = {c: np.array([fnum(r[c]) for r in chosen]) for c in
                  ("window", "gravity_err_deg", "velocity_err", "velocity_sigma", "velocity_nees")}  # fmt: skip
        nees = column["velocity_nees"][np.isfinite(column["velocity_nees"])]
        gravity, velocity = rms(column["gravity_err_deg"]), rms(column["velocity_err"])
        report.record(f"{name}, {kind}: gravity RMSE", gravity, "lower", "deg")
        report.record(f"{name}, {kind}: velocity RMSE", velocity, "lower", "m/s")
        report.record(f"{name}, {kind}: velocity NEES", float(np.mean(nees)), "lower")
        accuracy = f"gravity {gravity:.2f} deg, velocity {velocity:.3f} m/s (sigma {rms(column['velocity_sigma']):.3f})"
        consistency = f"NEES {np.mean(nees):.1f}, {np.mean(nees > CHI2_99_3DOF):.0%} above the 99 % quantile"
        report.note(f"{name}, {kind}: {len(chosen)}/{len(rows)}, window mean {column['window'].mean():.2f} s, "
                    f"{accuracy}, {consistency}")  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--euroc", type=Path, default=large_data_dir() / "euroc")
    ap.add_argument("--segment", type=float, default=2.0, help="s between starts")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out", default="stage1b_bias_study", help="gate_out subdirectory")
    args = ap.parse_args()

    out = gate_out(args.out)
    report = GateReport("Stage 1b study: initialization without prior biases on EuRoC")
    seqs = sequences.euroc(args.euroc)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for tracking in sequences.submit_tracking(ex, seqs):
            tracking.result()
        futures = {n: [ex.submit(run_variant, s, n, args.segment, out) for s in seqs] for n in VARIANTS}
        for name, runs in futures.items():
            record_variant(report, name, [row for f in runs for row in f.result()])
    return report.finish(out)


if __name__ == "__main__":
    raise SystemExit(main())
