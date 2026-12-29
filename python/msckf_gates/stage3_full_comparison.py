"""Stage 3 report: msckf_x next to other systems on every sequence, from runs already made and scored.

Ours is one setting of stage3_repeat_study, the median of its varied runs; the others are single runs of
stage3_baselines, stage3_openvio and stage3_visloc. All are whole-run ATEs (position + yaw alignment), so the report
also gives how much later than ours each system starts. Ratios are geometric means over the sequences both finished;
lost and missing runs are counted next to them.

  python -m msckf_gates.stage3_full_comparison --ours ../gate_out/stage3_landmarks_final --setting landmarks \\
      --system OpenVINS=RUN/stage3_baselines/openvins --system visloc=GATE_OUT/stage3_visloc ...
"""

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from msckf_gates.common import GateReport, gate_out
from msckf_gates.comparison import UZH_SUFFIX, ate_of, cell, geometric_mean_ratio, stamped_poses
from msckf_gates.stage3_repeat_study import VARIATIONS

DATASETS = {
    "EuRoC": "euroc_",
    "TUM-VI": "tumvi_",
    "UZH-FPV": "uzh_",
    "LaMAria, raw IMU": "lamaria_R_",
    "LaMAria, corrected IMU": "lamaria_rectified_R_",
}
TRAJECTORIES = ("est.txt", "trajectory.tum")


@dataclass(frozen=True)
class Column:
    """A system's ATE and first pose time by sequence name; NaN where it has none."""

    label: str
    ates_m: dict[str, float]
    starts_s: dict[str, float]


def start_of(run_dir: Path) -> float:
    for est in (run_dir / name for name in TRAJECTORIES):
        if est.exists() and (poses := stamped_poses(est)):
            return poses[0][0]
    return math.nan


def our_names(root: Path, setting: str) -> list[str]:
    """The sequences run with the setting, without those of a longer setting that ends in the same name."""
    suffix = f"_{setting}_1"
    names = sorted(d.name.removesuffix(suffix) for d in root.glob(f"*{suffix}") if d.is_dir())
    return [n for n in names if not any(n.startswith(f"{other}_") for other in names)]


def our_ates(root: Path, setting: str, name: str) -> list[float]:
    return [ate_of(root / f"{name}_{setting}_{v:g}" / "eval" / "metrics.csv") for v in VARIATIONS]


def our_column(root: Path, setting: str, names: list[str]) -> Column:
    ates = {n: float(np.median(our_ates(root, setting, n))) for n in names}
    return Column(f"msckf_x {setting}", ates, {n: start_of(root / f"{n}_{setting}_1") for n in names})


def our_lost_runs(root: Path, setting: str, names: list[str]) -> int:
    """Single runs without a usable ATE; the median hides one in three."""
    return sum(not math.isfinite(ate) for n in names for ate in our_ates(root, setting, n))


def system_column(label: str, root: Path, names: list[str]) -> Column:
    ates = {n: ate_of(root / n / "eval" / "metrics.csv") for n in names}
    return Column(label, ates, {n: start_of(root / n) for n in names})


def ate_table(columns: list[Column], names: list[str]) -> str:
    lines = ["| Sequence | " + " | ".join(c.label for c in columns) + " |", "| --- |" + " ---: |" * len(columns)]
    for n in names:
        lines.append(f"| {n.removesuffix(UZH_SUFFIX)} | " + " | ".join(cell(c.ates_m[n]) for c in columns) + " |")
    return "\n".join(lines)


def summary_table(ours: Column, others: list[Column], names: list[str]) -> str:
    """Ours over each other system, and how that system did."""
    lines = ["| Against | Ours / theirs | Sequences | Ours better on | Lost by them | No result "
             "| Start after ours, s |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]  # fmt: skip
    for other in others:
        rows = [[ours.ates_m[n], other.ates_m[n]] for n in names]
        ratio, n_common = geometric_mean_ratio(rows, 0, 1)
        better = sum(math.isfinite(a) and math.isfinite(b) and a < b for a, b in rows)
        delays = [d for n in names if math.isfinite(d := other.starts_s[n] - ours.starts_s[n])]
        delay = f"{np.median(delays):.1f}" if delays else "-"
        lost, missing = sum(math.isinf(b) for _, b in rows), sum(math.isnan(b) for _, b in rows)
        shown = f"{ratio:.2f}x" if n_common else "-"
        lines.append(f"| {other.label} | {shown} | {n_common} | {better} | {lost} | {missing} | {delay} |")
    lost_by_us = sum(math.isinf(ours.ates_m[n]) for n in names)
    return "\n".join(lines) + f"\n\nLost by {ours.label}: {lost_by_us} of {len(names)}."


def dataset_section(title: str, ours: Column, others: list[Column], names: list[str]) -> str:
    return f"## {title}\n\n{summary_table(ours, others, names)}\n\n{ate_table([ours, *others], names)}\n"


def parse_system(text: str) -> tuple[str, Path]:
    label, separator, root = text.partition("=")
    if not label or not separator or not Path(root).is_dir():
        raise argparse.ArgumentTypeError(f'"{text}" is not LABEL=DIRECTORY')
    return label, Path(root)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ours", type=Path, required=True, help="output of stage3_repeat_study")
    ap.add_argument("--setting", default="landmarks")
    ap.add_argument("--also", nargs="*", default=[], help="more settings of ours, shown as columns")
    ap.add_argument("--system", type=parse_system, action="append", required=True, help="LABEL=DIRECTORY, repeatable")
    ap.add_argument("--out", default="stage3_full_comparison", help="gate_out subdirectory")
    args = ap.parse_args()
    names = our_names(args.ours, args.setting)
    ours = our_column(args.ours, args.setting, names)
    others = [our_column(args.ours, s, names) for s in args.also]
    others += [system_column(label, root, names) for label, root in args.system]
    report = GateReport("Stage 3 report: msckf_x and other systems")
    report.check("sequences of ours without a score", sum(map(math.isnan, ours.ates_m.values())), "<=", 0)
    report.check("single runs of ours lost", our_lost_runs(args.ours, args.setting, names), "<=", 0)
    report.check("sequences", len(names), ">=", 1)
    out = gate_out(args.out)
    status = report.finish(out)
    by_dataset = {title: [n for n in names if n.startswith(prefix)] for title, prefix in DATASETS.items()}
    text = "\n".join(dataset_section(t, ours, others, subset) for t, subset in by_dataset.items() if subset)
    with open(out / "report.md", "a") as f:
        f.write(f"\n{text}")
    print(text)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
