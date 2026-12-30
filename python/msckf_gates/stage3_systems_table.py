"""Stage 3 report: ATE, ARE and NEES of msckf_x and the other systems on one dataset, from runs already scored.

Ours is one setting of stage3_repeat_study or stage3_tracker_study: ATE and ARE are medians of its varied runs, the
NEES is of the first. The others are single runs. NEES is computed for every system by the same code (msckf_nees) from
the pose covariance it recorded. OpenVIO records none: its runs are repeated with openvio_poses (tools/openvio_tracks)
and must give the poses of the scored run. visloc is an optimizer without a pose covariance.

Yaw and position are aligned at each system's first pose, which takes away the starting error but not the starting
uncertainty. So a system that starts with a large yaw sigma gets a low yaw NEES: do not rank systems by it, the heading
table gives the error and the sigmas (medians). The tilt is observable and needs no alignment, but errors of the ground
truth's attitude raise it.

Sequences whose ground truth covers fewer than 100 poses of our run are left out. Yaw drift and scale need a ground
truth without holes, and its clock corrected by the offset time_offset finds with our run.

The summary is over the sequences that all systems finished, except systems that finished fewer than half.

  python -m msckf_gates.stage3_systems_table --title EuRoC --ours DIR --setting LABEL --prefix euroc_ \\
      --system OpenVINS=DIR --openvio DIR --system visloc=DIR
"""

import argparse
import math
import shlex
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import astuple, dataclass
from pathlib import Path

import numpy as np

from msckf_gates.common import REPO, fnum, gate_out, read_csv, run, tool
from msckf_gates.comparison import UZH_SUFFIX, ate_of, stamped_poses
from msckf_gates.drift import Drift, drift_of_run
from msckf_gates.heading import Heading, heading_of, heading_table
from msckf_gates.stage3_full_comparison import our_names, parse_system
from msckf_gates.stage3_noise_study import geometric_mean, mean_nees
from msckf_gates.stage3_repeat_study import VARIATIONS
from time_offset import time_offset

OPENVIO_POSES = REPO / "build" / "openvio_tracks" / "openvio_poses"
MAX_POSE_DIFFERENCE = 1e-6  # between a repeated OpenVIO run and the scored one
MIN_SCORED_POSES = 100
POSE_COLUMNS, COVARIANCE_COLUMNS = 8, 20


NO_DRIFT = Drift(math.nan, math.nan, math.nan)


@dataclass(frozen=True)
class Score:
    """NaN where there is no value; an infinite ATE is a lost run."""

    ate_m: float = math.nan
    are_deg: float = math.nan
    nees_yaw: float = math.nan
    nees_tilt: float = math.nan
    nees_position: float = math.nan
    heading: Heading | None = None
    drift: Drift = NO_DRIFT

    @property
    def finished(self) -> bool:
        return math.isfinite(self.ate_m)

    def cell(self) -> str:
        if not self.finished:
            return "lost" if math.isinf(self.ate_m) else "-"
        nees = (
            ""
            if math.isnan(self.nees_yaw)
            else f" / {self.nees_yaw:.1f} / {self.nees_tilt:.1f} / {self.nees_position:.1f}"
        )
        return f"{self.ate_m:.3f} / {self.are_deg:.2f}{nees}"


Scores = dict[str, Score]  # by sequence name


@dataclass(frozen=True)
class Truth:
    """Ground truth of a sequence and how late its clock is, the same for all systems."""

    gt: Path
    delay_s: float


def are_of(run_dir: Path) -> float:
    return fnum(read_csv(run_dir / "eval" / "metrics.csv")[0]["ate_rot_rmse_deg"])


def nees_of(rows: list[dict[str, str]]) -> tuple[float, float, float, Heading | None]:
    return (
        mean_nees(rows, "nees_yaw", 1),
        mean_nees(rows, "nees_tilt", 2),
        mean_nees(rows, "nees_pos", 3),
        heading_of(rows),
    )


def our_score(runs: Path, setting: str, name: str, truth: Truth) -> Score:
    dirs = [runs / f"{name}_{setting}_{v:g}" for v in VARIATIONS]
    ate = float(np.median([ate_of(d / "eval" / "metrics.csv") for d in dirs]))
    are = float(np.median([are_of(d) for d in dirs]))
    drifts = [drift_of_run(d, truth.gt, truth.delay_s) for d in dirs]
    drift = Drift(*map(float, np.median([astuple(d) for d in drifts], axis=0)))
    return Score(ate, are, *nees_of(read_csv(dirs[0] / "frames.csv")), drift)


def ground_truth(runs: Path, setting: str, name: str) -> Path:
    """The file our own run was scored against, from the command in its log."""
    command = shlex.split((runs / f"{name}_{setting}_1_eval.log").read_text().splitlines()[0])
    return Path(command[command.index("--gt") + 1])


def truth_of(runs: Path, setting: str, name: str) -> Truth:
    gt = ground_truth(runs, setting, name)
    return Truth(gt, time_offset(runs / f"{name}_{setting}_1" / "est.txt", gt))


def scored_poses(runs: Path, setting: str, name: str) -> int:
    return int(fnum(read_csv(runs / f"{name}_{setting}_1" / "eval" / "metrics.csv")[0]["matched"]))


def has_covariance(est: Path) -> bool:
    return len(stamped_poses(est)[0][1].split()) == COVARIANCE_COLUMNS


def openvio_command(made_from: str, est: Path) -> list[str]:
    """openvio_poses with the data and options of the run that made_from.txt describes."""
    words = shlex.split(made_from.splitlines()[0])
    value = {key: words[words.index(key) + 1] for key in ("--dataset_path", "--config_path", "--output_path")}
    options = [w.removeprefix("--") for w in words[words.index("--output_path") + 2 :]]
    return [str(OPENVIO_POSES), value["--dataset_path"], value["--config_path"], str(est), *options]


def require_same_poses(repeated: Path, scored: Path) -> None:
    a, b = np.loadtxt(repeated, usecols=range(POSE_COLUMNS)), np.loadtxt(scored)
    if a.shape != b.shape or np.abs(a - b).max() > MAX_POSE_DIFFERENCE:
        raise RuntimeError(f"{repeated} does not repeat {scored}")


def openvio_estimate(run_dir: Path, out: Path) -> Path:
    """The run's poses with covariance; an earlier repetition is used again when it still has the scored poses."""
    est = out / "est.txt"
    if not est.exists():
        partial = out / "partial.txt"
        run(openvio_command((run_dir / "made_from.txt").read_text(), partial), log=out / "run.log")
        partial.rename(est)
    require_same_poses(est, run_dir / "est.txt")
    return est


def recorded_estimate(run_dir: Path, out: Path) -> Path | None:
    est = run_dir / "est.txt"
    return est if est.exists() and has_covariance(est) else None


def system_score(run_dir: Path, truth: Truth, out: Path, estimate: Callable[[Path, Path], Path | None]) -> Score:
    ate = ate_of(run_dir / "eval" / "metrics.csv")
    if not math.isfinite(ate):
        return Score(ate)
    out.mkdir(parents=True, exist_ok=True)
    est = estimate(run_dir, out)
    if est is None:
        return Score(ate, are_of(run_dir), drift=drift_of_run(run_dir, truth.gt, truth.delay_s))
    run([tool("msckf_nees"), "--est", est, "--gt", truth.gt, "--out", out / "nees.csv"], log=out / "nees.log")
    return Score(
        ate, are_of(run_dir), *nees_of(read_csv(out / "nees.csv")), drift_of_run(run_dir, truth.gt, truth.delay_s)
    )


def common_names(table: dict[str, Scores], names: list[str]) -> list[str]:
    """The sequences finished by all systems that finished at least half."""
    counted = [s for s in table.values() if 2 * sum(s[n].finished for n in names) >= len(names)]
    return [n for n in names if all(s[n].finished for s in counted)]


def drift_names(table: dict[str, Scores], common: list[str]) -> list[str]:
    """The common sequences where every system with all of them has yaw drift, scale error and scale drift."""
    counted = [s for s in table.values() if all(s[n].finished for n in common)]
    return [n for n in common if all(np.isfinite(astuple(s[n].drift)).all() for s in counted)]


def summary_row(label: str, scores: Scores, names: list[str], drifting: list[str]) -> str:
    finished = f"{sum(s.finished for s in scores.values())} of {len(scores)}"
    if not names or not all(scores[n].finished for n in names):
        return f"| {label} | {finished} | - | - | - | - | - | - | - | - |"
    common = [scores[n] for n in names]
    medians = [float(np.median(v)) for v in zip(*((s.nees_yaw, s.nees_tilt, s.nees_position) for s in common))]
    nees = " | ".join("-" if math.isnan(m) else f"{m:.1f}" for m in medians)
    ate, are = geometric_mean([s.ate_m for s in common]), geometric_mean([s.are_deg for s in common])
    yaw, scale, change = np.median([astuple(scores[n].drift) for n in drifting], axis=0) if drifting else [math.nan] * 3
    return f"| {label} | {finished} | {ate:.3f} | {are:.2f} | {yaw:.2f} | {scale:.2f} | {change:.2f} | {nees} |"


def common_headings(scores: Scores, names: list[str]) -> list[Heading]:
    """Empty unless the system has one for every name: medians over other sequences would not compare."""
    headings = [h for n in names if (h := scores[n].heading)]
    return headings if len(headings) == len(names) else []


def report_text(title: str, table: dict[str, Scores], names: list[str]) -> str:
    common = common_names(table, names)
    drifting = drift_names(table, common)
    summary = [f"## {title}", "", f"Over {len(common)} of {len(names)} sequences. "
               f"Yaw drift (deg per 100 m) and scale (%) over {len(drifting)} of them.", "",
               "| System | Finished | ATE, m | ARE, deg | Yaw drift | Scale error | Scale drift "
               "| NEES yaw | NEES tilt | NEES position |",
               "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
               *(summary_row(label, scores, common, drifting) for label, scores in table.items())]  # fmt: skip
    headings = {label: common_headings(scores, common) for label, scores in table.items()}
    rows = [f"| {n.removesuffix(UZH_SUFFIX)} | " + " | ".join(s[n].cell() for s in table.values()) + " |"
            for n in names]  # fmt: skip
    header = ["| Sequence | " + " | ".join(table) + " |", "| --- |" + " ---: |" * len(table)]
    return "\n".join([*summary, "", heading_table(headings), *header, *rows]) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--title", required=True)
    ap.add_argument("--ours", type=Path, required=True, help="output folder of our study")
    ap.add_argument("--setting", required=True)
    ap.add_argument("--prefix", required=True, help="of the sequence names")
    ap.add_argument("--system", type=parse_system, action="append", default=[], help="LABEL=DIRECTORY, repeatable")
    ap.add_argument("--openvio", type=Path)
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    found = [n for n in our_names(args.ours, args.setting) if n.startswith(args.prefix)]
    names = [n for n in found if scored_poses(args.ours, args.setting, n) >= MIN_SCORED_POSES]
    out = gate_out("stage3_systems_table") / args.title.replace(" ", "_")
    systems = [(label, root, recorded_estimate) for label, root in args.system]
    if args.openvio:
        systems.append(("OpenVIO", args.openvio, openvio_estimate))
    truths = {n: truth_of(args.ours, args.setting, n) for n in names}
    table = {"msckf_x": {n: our_score(args.ours, args.setting, n, truths[n]) for n in names}}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for label, root, estimate in systems:
            jobs = {n: ex.submit(system_score, root / n, truths[n], out / label / n, estimate) for n in names}
            table[label] = {n: job.result() for n, job in jobs.items()}
    text = report_text(args.title, table, names)
    if left_out := sorted(set(found) - set(names)):
        text += f"\nLeft out, under {MIN_SCORED_POSES} poses with ground truth: {', '.join(left_out)}.\n"
    (out / "report.md").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
