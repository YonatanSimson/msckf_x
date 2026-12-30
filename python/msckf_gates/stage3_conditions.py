"""Stage 3 study: under which conditions do yaw, scale and position drift, and does our filter know?

Every run is cut into stretches (conditions.py) and these are sorted by turn rate, speed and how many features survive.
Drift is the RMS over the stretches of a group. The systems are compared on the stretches that all of them have, so on
the same motion. The claimed yaw drift is of our filter only.

  python -m msckf_gates.stage3_conditions --ours DIR... --setting LABEL --system OpenVINS=DIR...

Writes gate_out/stage3_conditions/<seconds>s/report.md and stretches.csv.
"""

import argparse
import csv
import math
import shlex
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import astuple, dataclass, fields, replace
from pathlib import Path

import numpy as np

from msckf_gates.common import gate_out, read_csv
from msckf_gates.comparison import ate_of
from msckf_gates.conditions import Stretch, read_log, stretches, survival
from msckf_gates.drift import TRAJECTORY_FILES
from msckf_gates.stage3_full_comparison import our_names, parse_system
from msckf_gates.stage3_systems_table import MIN_SCORED_POSES, Truth, scored_poses, truth_of
from start_metrics import Poses, read_euroc_poses, read_tum

OURS = "msckf_x"
MIN_STRETCHES = 10  # in a group, to show its drift


@dataclass(frozen=True)
class Condition:
    title: str
    value: Callable[[Stretch], float]
    edges: tuple[float, ...]

    def groups(self) -> list[tuple[float, float]]:
        return list(zip((-math.inf, *self.edges), (*self.edges, math.inf)))


CONDITIONS = (
    Condition("Turn rate, deg/s", lambda s: s.turn_dps, (10.0, 20.0, 40.0, 60.0, 90.0)),
    Condition("Speed, m/s", lambda s: s.speed_mps, (0.1, 0.5, 1.0, 2.0, 4.0)),
    Condition("Features that survive an image (ours), %", lambda s: 100.0 * s.survival, (30.0, 60.0, 80.0, 90.0, 95.0)),
)
Key = tuple[str, int]  # sequence and place on the time grid
Runs = dict[str, dict[Key, Stretch]]  # by system


@dataclass(frozen=True)
class Job:
    system: str
    name: str
    run_dir: Path
    truth: Truth
    seconds: float


def measure_run(job: Job) -> list[Stretch]:
    """Nothing for a lost run: its stretches then count for no system."""
    if not math.isfinite(ate_of(job.run_dir / "eval" / "metrics.csv")):
        return []
    est = next(f for name in TRAJECTORY_FILES if (f := job.run_dir / name).exists())
    gt = read_euroc_poses(job.truth.gt)
    found = stretches(read_tum(est), Poses(gt.t - job.truth.delay_s, gt.p, gt.R), job.seconds)
    if job.system != OURS:
        return found
    log = read_log(read_csv(job.run_dir / "frames.csv"))
    features = survival(tracks_of(job.run_dir))
    return [
        replace(
            s,
            survival=features.during(s.cell, job.seconds),
            claimed_yaw_deg=log.claimed_yaw_deg(s.cell, job.seconds),
        )
        for s in found
    ]


def tracks_of(run_dir: Path) -> Path:
    """The tracks our filter ran on: the last --tracks of the command in its log."""
    words = shlex.split((run_dir.parent / f"{run_dir.name}.log").read_text().splitlines()[0])
    return Path([value for option, value in zip(words, words[1:]) if option == "--tracks"][-1])


def shared_stretches(runs: Runs) -> Runs:
    """The stretches all systems have, each with the survival of our features in it."""
    shared = set.intersection(*(set(run) for run in runs.values()))
    ours = runs[OURS]
    return {name: {k: replace(run[k], survival=ours[k].survival) for k in shared} for name, run in runs.items()}


def rms(values: list[float]) -> float:
    known = np.array([v for v in values if math.isfinite(v)])
    return math.sqrt(float(np.mean(known**2))) if len(known) else math.nan


def group_name(low: float, high: float) -> str:
    if math.isinf(low):
        return f"under {high:g}"
    return f"{low:g} and over" if math.isinf(high) else f"{low:g} to {high:g}"


def condition_table(condition: Condition, runs: Runs, quantity: Callable[[Stretch], float]) -> str:
    """RMS per group, for each system."""
    lines = [f"| {condition.title} | Stretches | " + " | ".join(runs) + " |", "| --- |" + " ---: |" * (1 + len(runs))]
    for low, high in condition.groups():
        keys = [k for k, s in runs[OURS].items() if low <= condition.value(s) < high]
        enough = len(keys) >= MIN_STRETCHES
        cells = [f"{rms([quantity(run[k]) for k in keys]):.2f}" if enough else "too few" for run in runs.values()]
        if keys:
            lines.append(f"| {group_name(low, high)} | {len(keys)} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def claim_table(condition: Condition, ours: list[Stretch]) -> str:
    """Our real against our claimed yaw drift."""
    lines = [f"| {condition.title} | Stretches | Real, deg | Claimed, deg | Real / claimed |",
             "| --- | ---: | ---: | ---: | ---: |"]  # fmt: skip
    for low, high in condition.groups():
        group = [s for s in ours if low <= condition.value(s) < high and math.isfinite(s.claimed_yaw_deg)]
        if len(group) >= MIN_STRETCHES:
            real, claimed = rms([s.yaw_deg for s in group]), rms([s.claimed_yaw_deg for s in group])
            ratio = f"{real / claimed:.1f}" if claimed > 0 else "-"
            lines.append(f"| {group_name(low, high)} | {len(group)} | {real:.2f} | {claimed:.2f} | {ratio} |")
    return "\n".join(lines) + "\n"


def report_text(runs: Runs, every_stretch_of_ours: list[Stretch], seconds: float) -> str:
    quantities: list[tuple[str, Callable[[Stretch], float]]] = [
        ("Yaw drift, deg", lambda s: s.yaw_deg),
        ("Scale error, %", lambda s: s.scale_pct),
        ("Position drift, m", lambda s: s.position_m),
    ]
    parts = ["# Drift by condition", "", f"RMS over the stretches of {seconds:g} s that all systems have.", ""]
    for title, quantity in quantities:
        parts += [f"## {title}", "", *(condition_table(c, runs, quantity) for c in CONDITIONS)]
    parts += ["## Our claimed yaw drift", "", "Over all stretches of our runs.", ""]
    parts += [claim_table(c, every_stretch_of_ours) for c in CONDITIONS]
    return "\n".join(parts)


def write_stretches(path: Path, runs: Runs) -> None:
    with path.open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["system", "sequence", *(c.name for c in fields(Stretch))])
        out.writerows([system, key[0], *astuple(s)] for system, run in runs.items() for key, s in sorted(run.items()))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ours", type=Path, nargs="+", required=True, help="output folders of our study")
    ap.add_argument("--setting", required=True)
    ap.add_argument("--system", type=parse_system, action="append", default=[], help="LABEL=DIRECTORY, repeatable")
    ap.add_argument("--skip", nargs="*", default=[], help="prefixes of sequences to leave out")
    ap.add_argument("--seconds", type=float, default=5.0, help="length of a stretch")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    jobs = []
    for root in args.ours:
        names = [n for n in our_names(root, args.setting) if scored_poses(root, args.setting, n) >= MIN_SCORED_POSES]
        for n in names:
            if n.startswith(tuple(args.skip)):
                continue
            truth = truth_of(root, args.setting, n)
            jobs.append(Job(OURS, n, root / f"{n}_{args.setting}_1", truth, args.seconds))
            jobs += [Job(label, n, folder / n, truth, args.seconds) for label, folder in args.system]
    lost: list[str] = []
    runs: Runs = {system: {} for system in [OURS, *(label for label, _ in args.system)]}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for job, found in zip(jobs, ex.map(measure_run, jobs)):
            lost += [] if found else [f"{job.system} {job.name}"]
            runs[job.system].update({(job.name, s.cell): s for s in found})
    out = gate_out("stage3_conditions") / "_without_".join([f"{args.seconds:g}s", *args.skip])
    out.mkdir(exist_ok=True)
    write_stretches(out / "stretches.csv", runs)
    text = report_text(shared_stretches(runs), list(runs[OURS].values()), args.seconds)
    text += f"\nWithout stretches (lost, or hardly any ground truth): {', '.join(lost) or 'none'}.\n"
    (out / "report.md").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
