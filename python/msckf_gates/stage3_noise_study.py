"""Stage 3 study: the filter's IMU and bearing noise on EuRoC, TUM-VI and LaMAria.

The filter uses the initialization's inflated noise (sequences.REAL_NOISE: IMU
densities x4, 2 px), which was tuned for the initialization only. This runs the
filter with other values, the initialization unchanged, without FEJ or with it
(--fej). Choose on one dataset, then check on the others: --datasets, --scales,
--pixels.

Per dataset and setting: divergences, the geometric mean of the ATE RMSE over
that of the present setting (a diverged run counts with the ATE at which a run
is called diverged), and the innovation's normalized square per row (NIS / rows,
1 when the noise fits), and the NEES of the tilt, yaw and position per
degree of freedom, averaged over each run (1 when the covariance is honest,
more when the filter is overconfident; yaw and position aligned at the start).
The NIS counts the features that passed the gate only. A study: its one check is that no run failed.
"""

import argparse
import itertools
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from msckf_gates import baselines, sequences
from msckf_gates.common import GateReport, data_dir, fnum, gate_out, large_data_dir, read_csv, run, tool
from msckf_gates.sequences import Sequence
from msckf_gates.stage3_real import MAX_ATE_FRACTION
from msckf_gates.stage3_uzh_study import score_run


@dataclass(frozen=True)
class Setting:
    scale: float  # of the IMU densities and the bias random walks
    pixels: float

    @property
    def label(self) -> str:
        return f"x{self.scale:g}_{self.pixels:g}px"


PRESENT = Setting(4.0, 2.0)  # sequences.REAL_NOISE


@dataclass(frozen=True)
class Result:
    ate_m: float  # capped at the divergence threshold when diverged
    diverged: bool
    nis_per_row: float
    rejected: float  # fraction of the features tested
    nees_tilt: float  # per degree of freedom, mean over the run
    nees_yaw: float
    nees_position: float


Job = tuple[Sequence, Setting]
Row = dict[str, str]  # of frames.csv
Results = dict[tuple[str, Setting], Result]  # by sequence name


def dataset_sequences(name: str) -> list[Sequence]:
    lamaria = [large_data_dir() / "lamaria" / "training" / s for s in sequences.LAMARIA]
    seqs = {
        "euroc": sequences.euroc(large_data_dir() / "euroc"),
        "tumvi": sequences.tumvi(data_dir() / "tumvi"),
        "tumvi_rooms": sequences.tumvi(data_dir() / "tumvi", [f"room{i}" for i in range(1, 7)]),
        "lamaria": sequences.converted("lamaria", lamaria),
        "lamaria_fisheye": sequences.lamaria_fisheye(lamaria),
    }[name]
    return [s for s in seqs if s.gt.exists()]


def nis_per_row(frames: list[Row]) -> float:
    rows = sum(fnum(f["rows"]) for f in frames)
    return sum(fnum(f["nis"]) for f in frames if fnum(f["rows"]) > 0) / rows if rows else float("nan")


def rejected_fraction(frames: list[Row]) -> float:
    """Of the features the chi-square gate tested; it expects 5 %."""
    rejected, used = (sum(fnum(f[k]) for f in frames) for k in ("rejected_chi2", "used"))
    return rejected / (rejected + used) if rejected + used else float("nan")


def mean_nees(frames: list[Row], column: str, dof: int) -> float:
    """Per degree of freedom over the images with ground truth, NaN without any."""
    values = [v for f in frames if not np.isnan(v := fnum(f[column]))]
    return float(np.mean(values)) / dof if values else float("nan")


def run_setting(seq: Sequence, setting: Setting, options: list[str], out: Path) -> Result | None:
    """None (logged) if a tool failed."""
    d = out / f"{seq.name}_{setting.label}"
    try:
        run([tool("msckf_run"), *seq.cam, "--tracks", sequences.tracks_csv(seq), "--imu-yaml", seq.imu_yaml,
             "--gt", seq.gt, "--bias", seq.bias, *seq.noise, "--filter-imu-noise-scale", setting.scale,
             "--filter-pixel-sigma", setting.pixels, *options, "--out", d], log=f"{d}.log")  # fmt: skip
        score = score_run(seq, d)
    except RuntimeError as e:
        print(f"{seq.name} {setting.label}: FAILED ({e})")
        return None
    limit = MAX_ATE_FRACTION * fnum(read_csv(d / "eval" / "metrics.csv")[0]["length_m"])
    frames = read_csv(d / "frames.csv")
    return Result(
        ate_m=limit if score.diverged else score.ate_m,
        diverged=score.diverged,
        nis_per_row=nis_per_row(frames),
        rejected=rejected_fraction(frames),
        nees_tilt=mean_nees(frames, "nees_tilt", 2),
        nees_yaw=mean_nees(frames, "nees_yaw", 1),
        nees_position=mean_nees(frames, "nees_pos", 3),
    )


def geometric_mean(ratios: list[float]) -> float:
    return float(np.exp(np.mean(np.log(ratios))))


def record_consistency(report: GateReport, label: str, runs: list[Result]) -> None:
    """Median and worst over the runs that did not diverge."""
    kept = [r for r in runs if not r.diverged]
    values = {
        "NIS per row": [r.nis_per_row for r in kept],
        "features rejected": [r.rejected for r in kept],
        "tilt NEES per dof": [r.nees_tilt for r in kept],
        "yaw NEES": [r.nees_yaw for r in kept],
        "position NEES per dof": [r.nees_position for r in kept],
    }
    known = {name: k for name, v in values.items() if (k := [x for x in v if not np.isnan(x)])}
    for name, v in known.items():
        report.record(f"{label}: {name}, median", float(np.median(v)), None if name == "NIS per row" else "lower")
    summary = ", ".join(f"{name} {np.median(v):.3f} (worst {max(v):.3f})" for name, v in known.items())
    report.note(f"{label}, not diverged: {summary}")


def record_accuracy(report: GateReport, label: str, runs: dict[str, Result], present: dict[str, Result]) -> None:
    diverged = sum(r.diverged for r in runs.values())
    ratio = geometric_mean([r.ate_m / present[n].ate_m for n, r in runs.items()])
    report.record(f"{label}: diverged", diverged, "lower")
    report.record(f"{label}: ATE / present setting, geometric mean", ratio, "lower")
    versus = [r.ate_m / p.ate_m for n, r in runs.items() if (p := baselines.published(n).get("OpenVINS"))]
    published = f", {geometric_mean(versus):.2f}x OpenVINS" if versus else ""
    report.note(f"{label}: {ratio:.2f}x the present ATE{published}, {diverged} of {len(runs)} diverged")


def record_dataset(report: GateReport, dataset: str, results: Results) -> None:
    """Every setting, over the sequences the present setting ran on."""
    present = {name: r for (name, s), r in results.items() if s == PRESENT}
    for setting in dict.fromkeys(s for _, s in results):
        runs = {name: r for (name, s), r in results.items() if s == setting and name in present}
        label = f"{dataset}, {setting.label}"
        if runs:
            record_accuracy(report, label, runs, present)
            record_consistency(report, label, list(runs.values()))


def ate_table(settings: list[Setting], results: Results) -> str:
    rows = [["Sequence", *(s.label for s in settings)], ["---"] * (len(settings) + 1)]
    for name in dict.fromkeys(n for n, _ in results):
        cells = [results.get((name, s)) for s in settings]
        rows.append([name, *("failed" if r is None else "div" if r.diverged else f"{r.ate_m:.3f}" for r in cells)])
    return "\n".join(f"| {' | '.join(r)} |" for r in rows)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=["euroc"])
    ap.add_argument("--scales", type=float, nargs="+", default=[1.0, 2.0, 4.0])
    ap.add_argument("--pixels", type=float, nargs="+", default=[0.5, 1.0, 1.5, 2.0])
    ap.add_argument("--settings", nargs="+", help="SCALE:PIXELS pairs instead of the grid")
    ap.add_argument("--fej", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="stage3_noise_study", help="gate_out subdirectory")
    return ap.parse_args()


def requested_settings(args: argparse.Namespace) -> list[Setting]:
    pairs = [s.split(":") for s in args.settings or []] or list(itertools.product(args.scales, args.pixels))
    return list(dict.fromkeys([PRESENT, *(Setting(float(a), float(b)) for a, b in pairs)]))


def unique_jobs(datasets: list[list[Sequence]], settings: list[Setting]) -> list[Job]:
    """Each sequence once, although datasets may overlap (tumvi contains tumvi_rooms)."""
    by_name = {seq.name: seq for seqs in datasets for seq in seqs}
    return list(itertools.product(by_name.values(), settings))


def run_jobs(jobs: list[Job], args: argparse.Namespace) -> Results:
    """The runs that succeeded."""
    out = gate_out(args.out)
    options = [] if args.fej else ["--no-fej"]
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for tracking in sequences.submit_tracking(ex, list({seq.name: seq for seq, _ in jobs}.values())):
            tracking.result()
        done = list(ex.map(lambda job: run_setting(job[0], job[1], options, out), jobs))
    return {(seq.name, setting): r for (seq, setting), r in zip(jobs, done) if r is not None}


def main() -> int:
    args = parse_args()
    settings = requested_settings(args)
    by_dataset = {name: dataset_sequences(name) for name in args.datasets}
    jobs = unique_jobs(list(by_dataset.values()), settings)
    results = run_jobs(jobs, args)
    mode = "FEJ" if args.fej else "no FEJ"
    report = GateReport(f"Stage 3 study: the filter's IMU and bearing noise, {mode}")
    report.check("runs failed", len(jobs) - len(results), "<=", 0)
    for name, seqs in by_dataset.items():
        names = {s.name for s in seqs}
        record_dataset(report, name, {k: r for k, r in results.items() if k[0] in names})
    status = report.finish(gate_out(args.out))
    table = f"\n{ate_table(settings, results)}\n"
    with open(gate_out(args.out) / "report.md", "a") as f:
        f.write(table)
    print(table)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
