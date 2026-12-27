"""Scoring shared by the benchmarks that run another system on our sequences
(stage3_visloc, stage3_openvio): its trajectory against ground truth with
tools/msckf_eval, against its published ATE, and next to the other systems.

Systems start at different times, so their whole-run ATEs cover different
paths; common_span_ates scores them over the time all of them ran.
"""

import math
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from msckf_gates.common import GateReport, fnum, read_csv, run, tool
from msckf_gates.sequences import Sequence
from msckf_gates.stage3_real import MAX_ATE_FRACTION

RELATIVE_TOLERANCE = 0.10
ABSOLUTE_TOLERANCE_M = 0.01
DATASETS = ("euroc_", "tumvi_", "uzh_", "")  # name prefixes of the ratios; "" is all of them
UZH_SUFFIX = "_snapdragon_with_gt"
TABLE_NOTE = "ATE RMSE in m; 'lost': over a tenth of the path, left out of the ratios; -: not run or failed."


@dataclass(frozen=True)
class Reference:
    """Ground truth and the msckf_eval alignment a trajectory is scored with."""

    gt: Path
    gt_format: str
    align: str


@dataclass(frozen=True)
class Scores:
    se3_m: float
    posyaw_m: float
    length_m: float

    @property
    def lost(self) -> bool:
        return math.isinf(ate_or_lost(self.posyaw_m, self.length_m))


@dataclass(frozen=True)
class System:
    """Where a system's scored runs are: <root>/<sequence><suffix>/{<trajectory>, eval/metrics.csv}."""

    label: str
    root: Path
    suffix: str = ""
    trajectory: str = "est.txt"

    def run_dir(self, seq: Sequence) -> Path:
        return self.root / f"{seq.name}{self.suffix}"

    def ate(self, seq: Sequence) -> float:
        est = self.run_dir(seq) / self.trajectory
        return ate_of(est.parent / "eval" / "metrics.csv") if est.exists() else math.nan


@dataclass(frozen=True)
class Comparison:
    """One row of ATEs per sequence, one column per header."""

    seqs: list[Sequence]
    headers: list[str]
    rows: list[list[float]]

    def table(self) -> str:
        lines = ["| Sequence | " + " | ".join(self.headers) + " |", "| --- |" + " ---: |" * len(self.headers)]
        lines += [
            f"| {s.name.removesuffix(UZH_SUFFIX)} | " + " | ".join(map(cell, r)) + " |"
            for s, r in zip(self.seqs, self.rows)
        ]
        return "\n".join(lines) + "\n"

    def note_ratios(self, report: GateReport, pairs: list[tuple[str, int, int]]) -> None:
        """Notes the geometric-mean ratio of each (label, numerator column, denominator column) per dataset."""
        for prefix in DATASETS:
            subset = [r for s, r in zip(self.seqs, self.rows) if s.name.startswith(prefix)]
            for label, a, b in pairs:
                ratio, n = geometric_mean_ratio(subset, a, b)
                if n:
                    report.note(f"{prefix.rstrip('_') or 'all'}: {label} ATE {ratio:.2f}x, geometric mean of {n}")


def ate_or_lost(ate_m: float, length_m: float) -> float:
    """The ATE, infinite when it is no longer a small part of the path."""
    return ate_m if ate_m <= MAX_ATE_FRACTION * length_m else math.inf


def ate_of(metrics_csv: Path) -> float:
    """Position + yaw ATE of a system's scored run: NaN when absent or failed, infinite when lost."""
    rows = read_csv(metrics_csv) if metrics_csv.exists() else []
    if not rows or rows[0]["error"]:
        return math.nan
    return ate_or_lost(fnum(rows[0]["ate_rmse_m"]), fnum(rows[0]["length_m"]))


def clear_run(d: Path, files: list[str]) -> None:
    """Removes a run's outputs and scores from d, so that a failed rerun leaves no older result."""
    for name in files:
        (d / name).unlink(missing_ok=True)
    for scores in ("eval", "eval_se3"):
        shutil.rmtree(d / scores, ignore_errors=True)


def evaluate(est: Path, ref: Reference, out: Path) -> dict[str, str]:
    """The msckf_eval metrics of est."""
    run([tool("msckf_eval"), "--gt", ref.gt, "--gt-format", ref.gt_format, "--est", est, "--align", ref.align,
         "--out", out], log=out.parent / f"{out.name}.log")  # fmt: skip
    metrics = read_csv(out / "metrics.csv")[0]
    if metrics["error"]:
        raise RuntimeError(f"msckf_eval: {metrics['error']}")
    return metrics


def score(est: Path, published: Reference, ours: Path) -> Scores:
    """Scores of est next to it (eval_se3/, eval/): against the published reference, and position + yaw against ours."""
    se3 = evaluate(est, published, est.parent / "eval_se3")
    posyaw = evaluate(est, Reference(ours, "euroc", "posyaw"), est.parent / "eval")
    return Scores(fnum(se3["ate_rmse_m"]), fnum(posyaw["ate_rmse_m"]), fnum(posyaw["length_m"]))


def cell(ate: float) -> str:
    if math.isinf(ate):
        return "lost"
    return "-" if math.isnan(ate) else f"{ate:.3f}"


def geometric_mean_ratio(rows: list[list[float]], numerator: int, denominator: int) -> tuple[float, int]:
    """Geometric mean of one column over another, and the sequences both finished."""
    pairs = [(r[numerator], r[denominator]) for r in rows]
    logs = [math.log(a / b) for a, b in pairs if math.isfinite(a) and math.isfinite(b)]
    return (float(np.exp(np.mean(logs))), len(logs)) if logs else (math.nan, 0)


def stamped_poses(est: Path) -> list[tuple[float, str]]:
    lines = [line for line in est.read_text().splitlines() if line.strip() and not line.startswith("#")]
    return [(float(line.split()[0]), line) for line in lines]


def common_span_ates(estimates: list[Path], gt: Path, out: Path) -> list[float]:
    """Position + yaw ATE of each trajectory over the time all of them cover, infinite when lost there."""
    poses = [stamped_poses(est) for est in estimates]
    if not all(poses):
        raise RuntimeError(f"empty trajectory among {', '.join(map(str, estimates))}")
    start, end = max(p[0][0] for p in poses), min(p[-1][0] for p in poses)
    ates = []
    for i, trajectory in enumerate(poses):
        d = out / str(i)
        d.mkdir(parents=True, exist_ok=True)
        (d / "est.txt").write_text("\n".join(line for t, line in trajectory if start <= t <= end) + "\n")
        m = evaluate(d / "est.txt", Reference(gt, "euroc", "posyaw"), d / "eval")
        ates.append(ate_or_lost(fnum(m["ate_rmse_m"]), fnum(m["length_m"])))
    return ates


def common_span_row(systems: list[System], seq: Sequence, out: Path) -> list[float]:
    """The systems' ATEs over their common time; a missing or lost run keeps its NaN or infinity and is not cut for."""
    row = [s.ate(seq) for s in systems]
    finished = [i for i, ate in enumerate(row) if math.isfinite(ate)]
    if finished:
        estimates = [systems[i].run_dir(seq) / systems[i].trajectory for i in finished]
        for i, ate in zip(finished, common_span_ates(estimates, seq.gt, out / seq.name)):
            row[i] = ate
    return row


def reproduced(ours: float, published: float) -> bool:
    return abs(ours - published) <= max(ABSOLUTE_TOLERANCE_M, RELATIVE_TOLERANCE * published)


def check_scored(report: GateReport, scores: dict[str, Scores], expected: list[str]) -> None:
    """Gates that something ran, and that every expected sequence was scored."""
    missing = [n for n in expected if n not in scores]
    for n in missing:
        report.note(f"not scored: {n}")
    report.check("runs scored", len(scores), ">=", 1)
    report.check("documented sequences not scored", len(missing), "<=", 0)


def check_reproduction(report: GateReport, ates: dict[str, float], published: dict[str, float]) -> None:
    """Gates the SE(3) ATEs against the published ones; sequences without an ATE are check_scored's."""
    off = [n for n, ate in published.items() if n in ates and not reproduced(ates[n], ate)]
    for n in off:
        report.note(f"not reproduced: {n}, published {published[n]:.3f} m, here {ates[n]:.3f} m")
    report.check("documented ATEs not reproduced", len(off), "<=", 0)


def record_scores(report: GateReport, label: str, scores: dict[str, Scores]) -> None:
    for name, s in scores.items():
        report.record(f"{label} {name}: ATE RMSE, SE(3)", s.se3_m, "lower", "m")
        report.record(f"{label} {name}: ATE RMSE", s.posyaw_m, "lower", "m")
        if s.lost:
            report.note(f"{label} {name}: LOST, ATE {s.posyaw_m:.2f} m over {s.length_m:.0f} m")


def git_version(repo: Path) -> str:
    try:
        return run(["git", "-C", repo, "describe", "--always", "--dirty"]).strip()
    except RuntimeError:
        return "unknown"
