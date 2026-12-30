"""Stage 3 goal check: is msckf_x equal to or better than OpenVINS? The rule is in msckf_gates.goal_rule.

msckf_x runs with one setting on every recording: 50 landmarks, FEJ after 0.5 m of motion, the candidate tracker, no
prior knowledge of the IMU biases. Only the IMU and pixel noise differ between datasets, as OpenVINS's configs do.
OpenVINS runs as a binary with its own configs (msckf_gates.stage3_baselines).

Both would repeat a run exactly, so the runs of both are varied alike: the filter's IMU noise by 10 %, and which
features are detected, by 4 to 5 % (our detection grid, OpenVINS's number of points).

Recordings without enough ground truth are left out, whatever the runs do: LaMAria R_11 to R_13.

  python -m msckf_gates.stage3_goal_check [--datasets euroc tumvi uzh lamaria_rectified] [--systems msckf_x openvins]
      [--reuse]

OpenVINS takes about as long as the recordings last. --systems with one system only makes its runs; without the runs of
both there is no verdict.
"""

import argparse
import math
import shutil
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import astuple, dataclass
from pathlib import Path
from queue import Queue

import numpy as np

from msckf_gates.common import GateReport, gate_out, read_csv, run, tool
from msckf_gates.comparison import UZH_SUFFIX, ate_of, cell, clear_run, stamped_poses
from msckf_gates.drift import Drift, drift_of_run
from msckf_gates.goal_rule import (
    MAX_MISSING_END,
    MAX_RATIO,
    MAX_TRUTH_SPACING_S,
    MIN_COVERAGE,
    MIN_TRUE_IMAGES,
    RECORDINGS,
    Ates,
    Verdict,
    median,
    verdict,
)
from msckf_gates.openvins_config import option, scale_imu_noise, set_options
from msckf_gates.sequences import Sequence
from msckf_gates.stage3_baselines import SYSTEMS, config_arg, euroc_dir, non_commercial, run_config
from msckf_gates.stage3_noise_study import Setting, dataset_sequences, run_setting
from msckf_gates.stage3_repeat_study import varied
from msckf_gates.stage3_tracker_study import CANDIDATE, MODES
from start_metrics import covered, read_euroc_poses
from time_offset import time_offset

DATASETS = tuple(RECORDINGS)
OURS, OPENVINS = "msckf_x", "openvins"
UNKNOWN_BIASES = ("--bias", "zero", "--gyro-bias-sigma", "0.1", "--acc-bias-sigma", "0.1")  # rad/s, m/s^2
FILTER = (*MODES["landmarks_travel0.5"], *UNKNOWN_BIASES)
FIRST_PORT = 11461  # of the ROS masters; other studies use others


@dataclass(frozen=True)
class Repeat:
    """How a run differs from the others."""

    noise: float  # factor on the filter's IMU noise
    grid_step_px: int  # ours: added to the detection grid
    points: float  # OpenVINS: factor on its number of points


# What the comments of OpenVINS's own configs advise for single recordings.
ADVISED = {"tumvi_room6": {"init_imu_thresh": "0.25"}}
RunFolder = Callable[[Sequence, Repeat, Path], Path]
REPEATS = (Repeat(1.0, 0, 1.0), Repeat(0.9, -2, 1.05), Repeat(1.1, 2, 0.95))


def grid_px(seq: Sequence) -> int:
    options = list(map(str, seq.front_end))
    return int(options[len(options) - options[::-1].index("--grid")])


def make_tracks(seq: Sequence, repeat: Repeat, out: Path) -> Path:
    grid = grid_px(seq) + repeat.grid_step_px
    folder = out / "tracks" / f"{seq.name}_grid{grid}"
    if not (folder / "tracks.csv").exists():
        partial = folder / "partial"
        run([tool("tracker_eval"), "tracks", *seq.cam, *seq.front_end, *CANDIDATE, "--grid", grid, "--out", partial],
            log=folder / "run.log")  # fmt: skip
        (partial / "tracks.csv").rename(folder / "tracks.csv")
    return folder / "tracks.csv"


def our_run(seq: Sequence, repeat: Repeat, out: Path) -> None:
    tracks = make_tracks(seq, repeat, out)
    d = our_dir(seq, repeat, out)
    clear_run(d, ["est.txt"])
    run_setting(seq, varied(seq, Setting(OURS, (*FILTER, "--tracks", str(tracks))), repeat.noise), [], out)


def our_dir(seq: Sequence, repeat: Repeat, out: Path) -> Path:
    return out / f"{seq.name}_{OURS}_{repeat.noise:g}"


def openvins_dir(seq: Sequence, repeat: Repeat, out: Path) -> Path:
    return out / f"{seq.name}_{OPENVINS}_{repeat.noise:g}"


def openvins_config(seq: Sequence, repeat: Repeat, out: Path) -> Path:
    """A copy of the config OpenVINS has for the sequence, varied."""
    given = Path(config_arg(OPENVINS, seq, out))
    source = given if given.is_absolute() else non_commercial() / SYSTEMS[OPENVINS] / "config" / given
    folder = out / "config" / openvins_dir(seq, repeat, out).name
    shutil.rmtree(folder, ignore_errors=True)
    shutil.copytree(source, folder)
    points = str(round(int(option(folder, "num_pts")) * repeat.points))
    set_options(folder, {"num_pts": points} | ADVISED.get(seq.name, {}))
    scale_imu_noise(folder, repeat.noise)
    return folder


def image_times(seq: Sequence) -> np.ndarray:
    rows = (euroc_dir(seq) / "mav0" / "cam0" / "data.csv").read_text().splitlines()
    return np.array([int(row.split(",")[0]) * 1e-9 for row in rows if row and not row.startswith("#")])


def complete(seq: Sequence, run_dir: Path) -> bool:
    """Covers enough of the recording, up to its end, without divergence."""
    est, summary = run_dir / "est.txt", run_dir / "run.csv"
    poses = stamped_poses(est) if est.exists() else []
    if not poses or (summary.exists() and read_csv(summary)[0]["diverged"] != "0"):
        return False
    images = image_times(seq)
    duration, first, last = images[-1] - images[0], poses[0][0], poses[-1][0]
    return bool(last - first >= MIN_COVERAGE * duration and images[-1] - last <= MAX_MISSING_END * duration)


def ate_or_lost(seq: Sequence, run_dir: Path) -> float:
    """Infinite when the run is lost by the rule."""
    ate = ate_of(run_dir / "eval" / "metrics.csv")
    return ate if math.isfinite(ate) and complete(seq, run_dir) else math.inf


def has_truth(seq: Sequence) -> bool:
    """Decided without any run, so that no system's failure leaves a recording out."""
    truth = read_euroc_poses(seq.gt)
    dense = float(np.median(np.diff(truth.t))) <= MAX_TRUTH_SPACING_S
    return dense and int(np.sum(covered(truth, image_times(seq)))) >= MIN_TRUE_IMAGES


def attempt(make_run: Callable[[Sequence, Repeat], None], seq: Sequence, repeat: Repeat) -> None:
    """A run that raises has no score, so it is lost; the others go on."""
    try:
        make_run(seq, repeat)
    except Exception as e:  # noqa: BLE001
        print(f"{seq.name} {repeat}: FAILED ({e!r})", flush=True)


def to_run(seqs: list[Sequence], folder: RunFolder, out: Path, reuse: bool) -> list[tuple[Sequence, Repeat]]:
    """All runs, or with reuse those without a score."""
    jobs = [(s, r) for r in REPEATS for s in seqs]
    return [(s, r) for s, r in jobs if not reuse or not (folder(s, r, out) / "eval" / "metrics.csv").exists()]


def make_our_runs(seqs: list[Sequence], out: Path, args: argparse.Namespace) -> None:
    with ThreadPoolExecutor(args.workers) as ex:
        for seq, repeat in to_run(seqs, our_dir, out, args.reuse):
            ex.submit(attempt, lambda s, r: our_run(s, r, out), seq, repeat)


def make_openvins_runs(seqs: list[Sequence], out: Path, args: argparse.Namespace) -> None:
    ports: "Queue[int]" = Queue()
    for port in range(FIRST_PORT, FIRST_PORT + args.openvins_workers):
        ports.put(port)

    def one(seq: Sequence, repeat: Repeat) -> None:
        d = openvins_dir(seq, repeat, out)
        clear_run(d, ["est.txt"])
        if error := run_config(OPENVINS, str(openvins_config(seq, repeat, out)), seq, d, ports):
            raise RuntimeError(error)

    with ThreadPoolExecutor(args.openvins_workers) as ex:
        for seq, repeat in to_run(seqs, openvins_dir, out, args.reuse):
            ex.submit(attempt, one, seq, repeat)


def run_dirs(seq: Sequence, out: Path) -> dict[str, list[Path]]:
    return {
        OURS: [our_dir(seq, r, out) for r in REPEATS],
        OPENVINS: [openvins_dir(seq, r, out) for r in REPEATS],
    }


def median_drift(seq: Sequence, dirs: list[Path], delay_s: float) -> Drift:
    drifts = [drift_of_run(d, seq.gt, delay_s) for d in dirs if math.isfinite(ate_or_lost(seq, d))]
    return Drift(*map(float, np.median([astuple(d) for d in drifts], axis=0)))


def drift_table(seqs: list[Sequence], out: Path) -> str:
    """Medians over the recordings that neither system lost and whose ground truth has no holes."""
    rows: dict[str, list[tuple[float, ...]]] = {OURS: [], OPENVINS: []}
    for seq in seqs:
        dirs = run_dirs(seq, out)
        if any(math.isinf(median([ate_or_lost(seq, d) for d in ds])) for ds in dirs.values()):
            continue
        first = next(d for d in dirs[OURS] if math.isfinite(ate_or_lost(seq, d)))
        delay_s = time_offset(first / "est.txt", seq.gt)
        drifts = {system: astuple(median_drift(seq, ds, delay_s)) for system, ds in dirs.items()}
        if all(np.isfinite(d).all() for d in drifts.values()):
            for system, d in drifts.items():
                rows[system].append(d)
    lines = [
        f"| {len(rows[OURS])} recordings | Yaw drift, deg per 100 m | Scale error, % | Scale drift, % |",
        "| --- | ---: | ---: | ---: |",
    ]
    for system, values in rows.items():
        cells = [f"{v:.2f}" for v in np.median(values, axis=0)] if values else ["-"] * 3
        lines.append(f"| {system} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def ate_table(ours: Ates, openvins: Ates) -> str:
    lines = ["| Recording | msckf_x, m | OpenVINS, m | Ratio |", "| --- | ---: | ---: | ---: |"]
    for name in ours:
        medians = [median(system[name]) for system in (ours, openvins)]
        cells = [f"{cell(m)} ({', '.join(map(cell, sorted(s[name])))})" for m, s in zip(medians, (ours, openvins))]
        ratio = f"{medians[0] / medians[1]:.2f}x" if all(map(math.isfinite, medians)) else "-"
        lines.append(f"| {name.removesuffix(UZH_SUFFIX)} | " + " | ".join(cells) + f" | {ratio} |")
    return "\n".join(lines) + "\n"


def record_verdict(report: GateReport, dataset: str, v: Verdict) -> None:
    report.check(f"{dataset}: ATE over OpenVINS, geometric mean", v.ratio, "<=", MAX_RATIO, "x")
    report.check(f"{dataset}: recordings msckf_x lost", len(v.ours_lost), "<=", 0)
    low, high = v.interval
    report.note(f"{dataset}: {v.ratio:.3f}x, 90 % interval {low:.2f} to {high:.2f}, better on {v.ours_better} of "
                f"{v.compared}; lost by msckf_x: {', '.join(v.ours_lost) or 'none'}, by OpenVINS: "
                f"{', '.join(v.openvins_lost) or 'none'}")  # fmt: skip


def judge(report: GateReport, dataset: str, seqs: list[Sequence], out: Path) -> str:
    ates = {system: {s.name: [ate_or_lost(s, d) for d in run_dirs(s, out)[system]] for s in seqs}
            for system in (OURS, OPENVINS)}  # fmt: skip
    record_verdict(report, dataset, verdict(ates[OURS], ates[OPENVINS]))
    return f"\n## {dataset}\n\n{ate_table(ates[OURS], ates[OPENVINS])}"


def counted_recordings(args: argparse.Namespace) -> dict[str, list[Sequence]]:
    """Those the rule names, by dataset; raises when one is not on the disk."""
    found = {d: dataset_sequences(d) for d in args.datasets}
    if missing := {d: len(seqs) for d, seqs in found.items() if len(seqs) != RECORDINGS[d]}:
        raise RuntimeError(f"recordings on the disk: {missing}, expected {RECORDINGS}")
    chosen = {d: [s for s in seqs if args.only in s.name and has_truth(s)] for d, seqs in found.items()}
    return {d: seqs for d, seqs in chosen.items() if seqs}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    ap.add_argument("--systems", nargs="+", choices=(OURS, OPENVINS), default=[OURS, OPENVINS])
    ap.add_argument("--only", default="", help="recordings whose name contains this")
    ap.add_argument("--reuse", action="store_true", help="keep the runs already scored")
    ap.add_argument("--workers", type=int, default=10, help="of msckf_x")
    ap.add_argument("--openvins-workers", type=int, default=4)
    ap.add_argument("--out", default="stage3_goal_check", help="gate_out subdirectory")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    out = gate_out(args.out)
    chosen = counted_recordings(args)
    every = [s for seqs in chosen.values() for s in seqs]
    if OURS in args.systems:
        make_our_runs(every, out, args)
    if OPENVINS in args.systems:
        make_openvins_runs(every, out, args)
    if len(args.systems) < 2:
        return 0
    whole = set(args.datasets) == set(DATASETS) and not args.only
    report = GateReport("Stage 3 goal check: msckf_x equal to or better than OpenVINS" if whole
                        else "Part of the stage 3 goal check: NOT the goal")  # fmt: skip
    sections = [judge(report, d, seqs, out) for d, seqs in chosen.items()]
    status = report.finish(out)
    append(out, sections)
    append(out, [f"\n## {d}, drift\n\n{drift_table(seqs, out)}" for d, seqs in chosen.items()])
    return status


def append(out: Path, sections: list[str]) -> None:
    text = "\n".join(sections)
    with open(out / "report.md", "a") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    raise SystemExit(main())
