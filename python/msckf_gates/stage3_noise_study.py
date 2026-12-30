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
from msckf_gates.common import FEJ_ONLY, GateReport, data_dir, fnum, gate_out, large_data_dir, read_csv, run, tool
from msckf_gates.sequences import Sequence
from msckf_gates.stage3_real import MAX_ATE_FRACTION
from msckf_gates.stage3_uzh_study import score_run

MOVING_MPS = 0.03  # ground-truth speed that is no stop
SPEED_SPAN_S = 0.2


@dataclass(frozen=True)
class Setting:
    label: str
    options: tuple[str, ...]  # of msckf_run, after the sequence's own


PRESENT = Setting("present", ())  # the sequence's own noise: x4, 2 px on all but UZH-FPV


def noise_setting(scale: float, pixels: float) -> Setting:
    """Of the filter only. The scale applies to the IMU densities and the bias random walks."""
    options = ("--filter-imu-noise-scale", f"{scale:g}", "--filter-pixel-sigma", f"{pixels:g}")
    return Setting(f"x{scale:g}_{pixels:g}px", options)


@dataclass(frozen=True)
class Holds:
    """Images held by the zero-velocity update."""

    total: int
    checked: int  # with ground truth
    moving: int  # of those, while the ground truth moves


@dataclass(frozen=True)
class Result:
    ate_m: float  # capped at the divergence threshold when diverged
    diverged: bool
    nis_per_row: float
    rejected: float  # fraction of the features tested
    nees_tilt: float  # per degree of freedom, mean over the run
    nees_yaw: float
    nees_position: float
    holds: Holds


Job = tuple[Sequence, Setting]
Row = dict[str, str]  # of frames.csv
Results = dict[tuple[str, Setting], Result]  # by sequence name


def dataset_sequences(name: str) -> list[Sequence]:
    training, rectified = (large_data_dir() / "lamaria" / folder for folder in ("training", "rectified"))
    lamaria = [training / s for s in sequences.LAMARIA]
    all_lamaria = [*sequences.LAMARIA, *sequences.LAMARIA_LONG]
    uzh = [large_data_dir() / "uzh_fpv" / f"{n}_snapdragon_with_gt" for n in sequences.UZH_FPV]
    seqs = {
        "euroc": sequences.euroc(large_data_dir() / "euroc"),
        "tumvi": sequences.tumvi(data_dir() / "tumvi"),
        "tumvi_rooms": sequences.tumvi(data_dir() / "tumvi", [f"room{i}" for i in range(1, 7)]),
        "uzh": sequences.uzh_fpv(uzh),
        "lamaria": sequences.converted("lamaria", lamaria),
        "lamaria_all": sequences.converted("lamaria", [training / s for s in all_lamaria]),
        "lamaria_rectified": sequences.lamaria_rectified([rectified / s for s in all_lamaria]),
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


def check_holds(frames: list[Row], gt_csv: Path) -> Holds:
    gt = np.loadtxt(gt_csv, delimiter=",", comments="#", usecols=range(4))
    held = np.array([fnum(f["t"]) for f in frames if f["zero_velocity"] == "1"])
    before, after = held - SPEED_SPAN_S / 2, held + SPEED_SPAN_S / 2
    t = gt[:, 0] * 1e-9
    covered = (before >= t[0]) & (after <= t[-1])
    steps = [np.interp(after, t, gt[:, k]) - np.interp(before, t, gt[:, k]) for k in (1, 2, 3)]
    moving = covered & (np.linalg.norm(steps, axis=0) / SPEED_SPAN_S > MOVING_MPS)
    return Holds(len(held), int(np.sum(covered)), int(np.sum(moving)))


def run_setting(seq: Sequence, setting: Setting, options: list[str], out: Path) -> Result | None:
    """None (logged) if a tool failed."""
    d = out / f"{seq.name}_{setting.label}"
    try:
        run([tool("msckf_run"), *seq.cam, "--tracks", sequences.tracks_csv(seq), "--imu-yaml", seq.imu_yaml,
             "--gt", seq.gt, "--bias", seq.bias, *seq.noise,
             *setting.options, *options, "--out", d], log=f"{d}.log")  # fmt: skip
        return scored(seq, d)
    except RuntimeError as e:
        print(f"{seq.name} {setting.label}: FAILED ({e})")
        return None


def scored(seq: Sequence, d: Path) -> Result:
    """The scores of a finished run in d."""
    score = score_run(seq, d)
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
        holds=check_holds(frames, seq.gt),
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
    total, checked, moving = (sum(getattr(r.holds, k) for r in runs.values()) for k in ("total", "checked", "moving"))
    report.record(f"{label}: diverged", diverged, "lower")
    report.record(f"{label}: images held while moving", moving, "lower")
    report.record(f"{label}: ATE / present setting, geometric mean", ratio, "lower")
    versus = [r.ate_m / p.ate_m for n, r in runs.items() if (p := baselines.published(n).get("OpenVINS"))]
    published = f", {geometric_mean(versus):.2f}x OpenVINS" if versus else ""
    report.note(f"{label}: {ratio:.2f}x the present ATE{published}, {diverged} of {len(runs)} diverged, "
                f"{total} images held, {moving} of the {checked} with ground truth while moving")  # fmt: skip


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


def study_parser(description: str | None) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=["euroc"])
    ap.add_argument("--fej", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    return ap


def parse_args() -> argparse.Namespace:
    ap = study_parser(__doc__)
    ap.add_argument("--scales", type=float, nargs="+", default=[1.0, 2.0, 4.0])
    ap.add_argument("--pixels", type=float, nargs="+", default=[0.5, 1.0, 1.5, 2.0])
    ap.add_argument("--settings", nargs="+", help="SCALE:PIXELS pairs instead of the grid")
    ap.add_argument("--out", default="stage3_noise_study", help="gate_out subdirectory")
    return ap.parse_args()


def requested_settings(args: argparse.Namespace) -> list[Setting]:
    pairs = [s.split(":") for s in args.settings or []] or list(itertools.product(args.scales, args.pixels))
    return [noise_setting(float(a), float(b)) for a, b in pairs]


def unique_jobs(datasets: list[list[Sequence]], settings: list[Setting]) -> list[Job]:
    """Each sequence once, although datasets may overlap (tumvi contains tumvi_rooms)."""
    by_name = {seq.name: seq for seqs in datasets for seq in seqs}
    return list(itertools.product(by_name.values(), settings))


def run_jobs(jobs: list[Job], args: argparse.Namespace) -> Results:
    """The runs that succeeded."""
    out = gate_out(args.out)
    options = [*FEJ_ONLY] if args.fej else ["--no-fej"]
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for tracking in sequences.submit_tracking(ex, list({seq.name: seq for seq, _ in jobs}.values())):
            tracking.result()
        done = list(ex.map(lambda job: run_setting(job[0], job[1], options, out), jobs))
    return {(seq.name, setting): r for (seq, setting), r in zip(jobs, done) if r is not None}


def run_study(title: str, settings: list[Setting], args: argparse.Namespace) -> int:
    """Compares the settings with the present one and writes the report; the gate's exit status."""
    settings = [PRESENT, *settings]
    by_dataset = {name: dataset_sequences(name) for name in args.datasets}
    jobs = unique_jobs(list(by_dataset.values()), settings)
    results = run_jobs(jobs, args)
    report = GateReport(f"{title}, {'FEJ' if args.fej else 'no FEJ'}")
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


def main() -> int:
    args = parse_args()
    return run_study("Stage 3 study: the filter's IMU and bearing noise", requested_settings(args), args)


if __name__ == "__main__":
    raise SystemExit(main())
