"""Stage 3 study: what does the filter make of the camera calibration, and does estimating the image center help?

Repeats stored runs with the image center fixed and estimated (msckf_run --image-center-sigma). Recordings with one
calibration must agree on it: a spread between them well above the claimed sigma means that the filter is too sure.

  python -m msckf_gates.stage3_calibration_states --ours DIR [DIR ...] --setting LABEL --group uzh_indoor_45 euroc ...

Writes gate_out/stage3_calibration_states/LABEL/report.md.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from msckf_gates.common import gate_out, read_csv
from msckf_gates.comparison import UZH_SUFFIX, ate_of
from msckf_gates.stage3_full_comparison import our_names
from msckf_gates.stage3_intrinsics_study import rerun
from msckf_gates.stage3_noise_study import geometric_mean
from msckf_gates.stage3_repeat_study import VARIATIONS

CENTER_SIGMA_PX = 3.0
OPTIONS: dict[str, list[str]] = {"fixed": [], "estimated": ["--image-center-sigma", f"{CENTER_SIGMA_PX:g}"]}
COLUMNS: dict[str, tuple[str, ...]] = {
    "center_px": ("center_dx", "center_dy"),
    "center_sigma_px": ("center_sigma_x", "center_sigma_y"),
    "turn_deg": ("ext_rx", "ext_ry", "ext_rz"),
    "shift_cm": ("ext_dx", "ext_dy", "ext_dz"),
}


HEADER = ("Recording", "ATE fixed, m", "estimated, m", "Center, px", "Claimed sigma, px", "Turn fixed, deg",
          "Turn estimated, deg", "Shift fixed, cm", "Shift estimated, cm")  # fmt: skip


@dataclass(frozen=True)
class Calibration:
    """Changes from the published calibration at the end of a run."""

    center_px: np.ndarray
    center_sigma_px: np.ndarray
    turn_deg: np.ndarray  # of the camera, about its own axes
    shift_cm: np.ndarray


@dataclass(frozen=True)
class Recording:
    """One recording with one way to treat the center."""

    ate_m: float  # median of the varied runs
    calibration: Calibration  # of the run with the nominal IMU noise


Outcomes = dict[str, dict[str, Recording]]  # by recording, then by key of OPTIONS


def final_calibration(frames_csv: Path) -> Calibration:
    last = read_csv(frames_csv)[-1]
    return Calibration(**{field: np.array([float(last[c]) for c in cols]) for field, cols in COLUMNS.items()})


def recording(run_dirs: dict[float, Path]) -> Recording:
    ates = [ate_of(d / "eval" / "metrics.csv") for d in run_dirs.values()]
    return Recording(float(np.median(ates)), final_calibration(run_dirs[1.0] / "frames.csv"))


def spread_over_claim(calibrations: list[Calibration]) -> np.ndarray:
    """The center's standard deviation between recordings over the claimed sigma (RMS), per axis."""
    centers = np.array([c.center_px for c in calibrations])
    claimed = np.sqrt(np.mean(np.square([c.center_sigma_px for c in calibrations]), axis=0))
    return np.std(centers, axis=0, ddof=1) / claimed


def vector(values: np.ndarray) -> str:
    return ", ".join(f"{v:+.2f}" for v in values)


def group_section(group: str, outcomes: Outcomes) -> str:
    kept = [r for r in outcomes.values() if all(np.isfinite(x.ate_m) for x in r.values())]
    ratios = [r["estimated"].ate_m / r["fixed"].ate_m for r in kept]
    estimated = [r["estimated"].calibration for r in outcomes.values()]
    better = f"better on {sum(r < 1 for r in ratios)} of {len(ratios)}; {len(outcomes) - len(kept)} lost"
    over_fixed = f"{geometric_mean(ratios):.3f}x (median {np.median(ratios):.3f}x)"
    lines = [f"## {group}", "", f"ATE with the center estimated over fixed: {over_fixed}, {better}."]
    if len(estimated) > 1:
        x, y = spread_over_claim(estimated)
        lines.append(f"Center's spread between recordings over its claimed sigma: {x:.1f} in x, {y:.1f} in y.")
    lines += ["", "| " + " | ".join(HEADER) + " |",
              "| --- |" + " ---: |" * (len(HEADER) - 1)]  # fmt: skip
    for name, r in outcomes.items():
        fixed, free = r["fixed"].calibration, r["estimated"].calibration
        ates = [f"{r[label].ate_m:.3f}" for label in OPTIONS]
        sigma = " / ".join(f"{x:.2f}" for x in free.center_sigma_px)
        turns = [vector(c.turn_deg) for c in (fixed, free)]
        shifts = [f"{np.linalg.norm(c.shift_cm):.1f}" for c in (fixed, free)]
        cells = [name.removesuffix(UZH_SUFFIX), *ates, vector(free.center_px), sigma, *turns, *shifts]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join([*lines, ""])


def stored_runs(folders: list[Path], setting: str) -> dict[str, dict[float, Path]]:
    """By recording and variation of the IMU noise."""
    return {n: {v: d / f"{n}_{setting}_{v:g}" for v in VARIATIONS} for d in folders for n in our_names(d, setting)}


def run_all(stored: dict[str, dict[float, Path]], workers: int, out: Path) -> Outcomes:
    with ThreadPoolExecutor(max_workers=workers) as ex:
        jobs = {
            (name, label, v): ex.submit(rerun, d, options, out / f"{name}_{label}_{v:g}")
            for name, dirs in stored.items()
            for v, d in dirs.items()
            for label, options in OPTIONS.items()
        }
        return {
            name: {label: recording({v: jobs[name, label, v].result() for v in dirs}) for label in OPTIONS}
            for name, dirs in stored.items()
        }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ours", type=Path, nargs="+", required=True, help="output folders of our studies")
    ap.add_argument("--setting", required=True)
    ap.add_argument("--group", nargs="+", required=True, help="prefixes of recordings with one camera calibration")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    out = gate_out(f"stage3_calibration_states/{args.setting}")
    stored = {n: d for n, d in stored_runs(args.ours, args.setting).items() if n.startswith(tuple(args.group))}
    if unknown := [g for g in args.group if not any(n.startswith(g) for n in stored)]:
        ap.error(f"no stored run starts with {unknown}")
    outcomes = run_all(stored, args.workers, out)
    sections = [group_section(g, {n: r for n, r in outcomes.items() if n.startswith(g)}) for g in args.group]
    text = "\n".join(sections)
    (out / "report.md").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
