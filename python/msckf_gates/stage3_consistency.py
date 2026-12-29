"""Stage 3 study: accuracy and consistency of finished runs, ATE, ARE, NIS and NEES in one table.

  python -m msckf_gates.stage3_consistency --runs stage3_tracker_study_euroc --settings ours_fej ours_landmarks

Reads one run per sequence, <sequence>_<setting>_1, below the gate_out subdirectory --runs.

Per setting: the geometric mean of the
ATE (m) and of the ARE (absolute rotation error, deg; both RMSE after aligning position and yaw), the NIS per row and
the share of features the chi-square gate rejects, and the NEES of yaw and position per degree of freedom. NIS and
NEES are 1 when the filter's uncertainty is right; NEES above 1 means overconfident. They are averaged over each run,
then the median over the sequences is shown, and for NEES also the worst sequence. The NIS counts only the features
that passed the gate, of the window update: not the landmarks'.
"""

import argparse
from dataclasses import astuple, dataclass
from pathlib import Path

import numpy as np

from msckf_gates.common import fnum, gate_out, read_csv
from msckf_gates.stage3_noise_study import geometric_mean, mean_nees, nis_per_row, rejected_fraction


@dataclass(frozen=True)
class RunScore:
    ate_m: float
    are_deg: float
    nis: float
    rejected: float
    nees_yaw: float
    nees_position: float


def score_run(run_dir: Path) -> RunScore:
    metrics = read_csv(run_dir / "eval" / "metrics.csv")[0]
    frames = read_csv(run_dir / "frames.csv")
    return RunScore(
        ate_m=fnum(metrics["ate_rmse_m"]),
        are_deg=fnum(metrics["ate_rot_rmse_deg"]),
        nis=nis_per_row(frames),
        rejected=rejected_fraction(frames),
        nees_yaw=mean_nees(frames, "nees_yaw", 1),
        nees_position=mean_nees(frames, "nees_pos", 3),
    )


def summary_row(label: str, scores: list[RunScore]) -> str:
    ate, are, nis, rejected, yaw, position = (list(column) for column in zip(*map(astuple, scores)))
    return (
        f"| {label} | {geometric_mean(ate):.3f} | {geometric_mean(are):.2f} | {np.nanmedian(nis):.3f} "
        f"| {np.nanmedian(rejected):.1%} | {np.nanmedian(yaw):.1f} / {np.nanmax(yaw):.0f} "
        f"| {np.nanmedian(position):.1f} / {np.nanmax(position):.0f} |"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True, help="gate_out subdirectory")
    ap.add_argument("--settings", nargs="+", required=True)
    ap.add_argument("--sequences", nargs="+", default=[""], help="parts of the sequence names")
    args = ap.parse_args()
    root = gate_out(args.runs)
    suffix = f"_{args.settings[0]}_1"
    names = sorted(d.name.removesuffix(suffix) for d in root.glob(f"*{suffix}") if (d / "eval").is_dir())
    names = [n for n in names if any(part in n for part in args.sequences)]
    print(f"{len(names)} sequences\n")
    print("| Setting | ATE, m | ARE, deg | NIS | Rejected | NEES yaw, median / worst | NEES position |")
    print("| --- |" + " ---: |" * 6)
    for setting in args.settings:
        print(summary_row(setting, [score_run(root / f"{n}_{setting}_1") for n in names]))


if __name__ == "__main__":
    main()
