"""Compares the runs of two output folders of a stage 3 study, before and after a code change.

Per dataset: the geometric mean of the ATE ratio, the images held by the
zero-velocity update and the median position NEES per degree of freedom. Per
sequence that changed by more than 3 %, or whose largest tilt error in the 5 s
after the first feature update changed by more than 0.2 deg: the same.

  python python/compare_studies.py BEFORE AFTER [--setting present]
"""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from msckf_gates.common import fnum, read_csv

START_S = 5.0


@dataclass(frozen=True)
class Outcome:
    ate_m: float
    held: int
    start_tilt_deg: float  # NaN without ground truth there
    nees_position: float


def load_outcome(run_dir: Path) -> Outcome:
    frames = read_csv(run_dir / "frames.csv")
    t, used, held, tilt, nees = (
        np.array([fnum(f[k]) for f in frames]) for k in ("t", "used", "zero_velocity", "tilt_err_deg", "nees_pos")
    )
    first = t[np.argmax(used > 0)]
    start = tilt[(t >= first) & (t < first + START_S) & np.isfinite(tilt)]
    ate = fnum(read_csv(run_dir / "eval" / "metrics.csv")[0]["ate_rmse_m"])
    return Outcome(
        ate, int(held.sum()), float(start.max()) if len(start) else float("nan"), float(np.nanmean(nees)) / 3
    )


def dataset_of(name: str) -> str:
    return "lamaria_fisheye" if name.startswith("lamaria_fisheye") else name.split("_")[0]


def changed(before: Outcome, after: Outcome) -> bool:
    return abs(after.ate_m / before.ate_m - 1.0) > 0.03 or abs(after.start_tilt_deg - before.start_tilt_deg) > 0.2


def describe(name: str, before: Outcome, after: Outcome) -> str:
    return (
        f"  {name}: ATE {before.ate_m:.3f} -> {after.ate_m:.3f} m, held {before.held} -> {after.held}, "
        f"start tilt {before.start_tilt_deg:.2f} -> {after.start_tilt_deg:.2f} deg, "
        f"position NEES {before.nees_position:.1f} -> {after.nees_position:.1f}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("before", type=Path)
    ap.add_argument("after", type=Path)
    ap.add_argument("--setting", default="present")
    args = ap.parse_args()
    pairs: dict[str, dict[str, tuple[Outcome, Outcome]]] = defaultdict(dict)
    for run in sorted(p for p in args.after.glob(f"*_{args.setting}") if p.is_dir()):
        name = run.name.removesuffix(f"_{args.setting}")
        pairs[dataset_of(name)][name] = (load_outcome(args.before / run.name), load_outcome(run))
    for dataset, runs in pairs.items():
        ratio = np.exp(np.mean([np.log(b.ate_m / a.ate_m) for a, b in runs.values()]))
        held = [sum(pair[k].held for pair in runs.values()) for k in (0, 1)]
        nees = [np.median([pair[k].nees_position for pair in runs.values()]) for k in (0, 1)]
        print(
            f"{dataset}, {len(runs)} runs: ATE {ratio:.3f}x, held {held[0]} -> {held[1]}, "
            f"NEES {nees[0]:.2f} -> {nees[1]:.2f}"
        )
        for name, (a, b) in runs.items():
            if changed(a, b):
                print(describe(name, a, b))


if __name__ == "__main__":
    main()
