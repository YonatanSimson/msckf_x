"""Stage 3 study: what makes the filter diverge on UZH-FPV.

visloc-rs (MIT / Apache-2.0) finishes all 16 flights with the front end we also
use (Basalt's frame-to-frame flow, 50 px grid, 0.2 px round trip), a static hold
at the start, lower IMU noise and one more pyramid level. Each variant changes one of these:
  noise   gyro and accelerometer densities: the published ones x4 (ours, tuned
          on EuRoC and TUM-VI), the published ones, visloc's, or OpenVINS's. The
          bias random walks stay at the published ones, x4 with the first;
  pixels  bearing noise, px;
  levels  pyramid levels of the flow.
Runs without FEJ, or with it (--fej). Reports divergences, the mean ATE RMSE of the runs that
finished with the worst of them, and the track lengths per pyramid depth. A
study: its one check is that no run failed; a divergence is a result.
"""

import argparse
import itertools
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from msckf_gates import sequences
from msckf_gates.common import (
    FEJ_ONLY,
    GateReport,
    basalt_flow_args,
    fnum,
    gate_out,
    large_data_dir,
    read_csv,
    run,
    tool,
)
from msckf_gates.sequences import Sequence
from msckf_gates.stage3_real import MAX_ATE_FRACTION, score_trajectory

NOISE_KEYS = ("gyroscope_noise_density", "accelerometer_noise_density")


def densities(imu_yaml: Path) -> tuple[float, float]:
    """Gyro and accelerometer noise densities of an IMU yaml."""
    values = yaml.safe_load(imu_yaml.read_text())
    return float(values[NOISE_KEYS[0]]), float(values[NOISE_KEYS[1]])


PUBLISHED_NOISE = (0.05, 0.1)  # rad/s/sqrt(Hz), m/s^2/sqrt(Hz): UZH-FPV's calibration
VISLOC_NOISE = densities(sequences.UZH_FPV_IMU)  # the adopted ones, from visloc-rs
OPENVINS_NOISE = (1.6968e-4, 2.0e-3)  # its uzhfpv_* configs: EuRoC's densities, with 1.5 px


@dataclass(frozen=True)
class Variant:
    label: str
    noise: tuple[float, float]  # gyro, accelerometer
    pixels: float = 2.0
    levels: int = 3
    scale: float = 1.0  # of the densities and the bias random walks


VARIANTS: list[Variant] = [
    Variant("published_x4", PUBLISHED_NOISE, scale=4.0),
    Variant("published", PUBLISHED_NOISE),
    Variant("visloc", VISLOC_NOISE),
    Variant("visloc_1px", VISLOC_NOISE, pixels=1.0),
    Variant("openvins", OPENVINS_NOISE),
    Variant("openvins_1.5px", OPENVINS_NOISE, pixels=1.5),
    Variant("visloc_4levels", VISLOC_NOISE, levels=4),
]


@dataclass(frozen=True)
class Score:
    ate_m: float
    diverged: bool


def tracks_csv(seq: Sequence, levels: int, out: Path) -> Path:
    return out / f"tracks_{levels}levels_{seq.name}" / "tracks.csv"


def track(seq: Sequence, levels: int, out: Path) -> None:
    csv = tracks_csv(seq, levels, out)
    if not csv.exists():
        front_end = basalt_flow_args(sequences.grid_px(seq))
        run([tool("tracker_eval"), "tracks", *seq.cam, *front_end, "--levels", levels, "--out", csv.parent],
            log=f"{csv.parent}.log")  # fmt: skip


def write_imu_yaml(seq: Sequence, variant: Variant, path: Path) -> None:
    """The sequence's IMU yaml with the variant's noise densities."""
    values = dict(zip(NOISE_KEYS, variant.noise))
    lines = [line for line in Path(seq.imu_yaml).read_text().splitlines() if line.split(":")[0] not in values]
    path.write_text("\n".join([*lines, *(f"{k}: {v}" for k, v in values.items())]) + "\n")


def score_run(seq: Sequence, d: Path) -> Score:
    """Scores the finished msckf_run output in d."""
    score_trajectory(seq, d)
    metrics = read_csv(d / "eval" / "metrics.csv")[0]
    ate = fnum(metrics["ate_rmse_m"])
    lost = read_csv(d / "run.csv")[0]["diverged"] == "1" or bool(metrics["error"])
    return Score(ate, lost or not ate <= MAX_ATE_FRACTION * fnum(metrics["length_m"]))


def run_variant(seq: Sequence, variant: Variant, options: list[str], out: Path) -> Score:
    d = out / f"{seq.name}_{variant.label}"
    d.mkdir(parents=True, exist_ok=True)
    write_imu_yaml(seq, variant, d / "imu.yaml")
    run([tool("msckf_run"), *seq.cam, "--tracks", tracks_csv(seq, variant.levels, out), "--imu-yaml", d / "imu.yaml",
         "--imu-noise-scale", variant.scale, "--pixel-sigma", variant.pixels, *options, "--out", d],
        log=f"{d}.log")  # fmt: skip
    return score_run(seq, d)


def score_variant(seq: Sequence, variant: Variant, options: list[str], out: Path) -> Score | None:
    """The run's score, None (logged) if a tool failed."""
    try:
        return run_variant(seq, variant, options, out)
    except RuntimeError as e:
        print(f"{seq.name} {variant.label}: FAILED ({e})")
        return None


def mean_track_length(csv: Path) -> float:
    """Images per track."""
    with open(csv) as f:
        next(f)
        lengths = Counter(line.split(",")[2] for line in f)
    return float(np.mean(list(lengths.values())))


def record_variant(report: GateReport, variant: Variant, scores: list[Score]) -> None:
    finished = [s.ate_m for s in scores if not s.diverged]
    mean = float(np.mean(finished)) if finished else float("nan")
    worst = max(finished, default=float("nan"))
    diverged = len(scores) - len(finished)
    report.record(f"{variant.label}: diverged", diverged, "lower")
    report.record(f"{variant.label}: mean ATE RMSE of the finished runs", mean, "lower", "m")
    outcome = f"{diverged} of {len(scores)} diverged, the others {mean:.2f} m on average, worst {worst:.2f} m"
    report.note(f"{variant.label}: {outcome}")


def ate_table(seqs: list[Sequence], scores: dict[tuple[str, str], Score]) -> str:
    rows = [["Sequence", *(v.label for v in VARIANTS)], ["---"] * (len(VARIANTS) + 1)]
    for s in seqs:
        cells = [scores.get((s.name, v.label)) for v in VARIANTS]
        rows.append([s.name, *("failed" if x is None else "div" if x.diverged else f"{x.ate_m:.2f}" for x in cells)])
    return "\n".join(f"| {' | '.join(r)} |" for r in rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--uzh-fpv", type=Path, default=large_data_dir() / "uzh_fpv")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--fej", action="store_true")
    ap.add_argument("--out", help="gate_out subdirectory (default: stage3_uzh_study, with --fej stage3_uzh_study_fej)")
    args = ap.parse_args()

    mode = "FEJ" if args.fej else "no FEJ"
    out = gate_out(args.out or ("stage3_uzh_study_fej" if args.fej else "stage3_uzh_study"))
    options = [*FEJ_ONLY] if args.fej else ["--no-fej"]
    report = GateReport(f"Stage 3 study: IMU noise and pyramid depth on UZH-FPV, {mode}")
    seqs = sequences.converted("uzh", [args.uzh_fpv / f"{n}_snapdragon_with_gt" for n in sequences.UZH_FPV])
    levels = sorted({v.levels for v in VARIANTS})
    jobs = list(itertools.product(seqs, VARIANTS))
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(lambda job: track(job[0], job[1], out), itertools.product(seqs, levels)))
        results = list(ex.map(lambda job: score_variant(job[0], job[1], options, out), jobs))
    scores = {(s.name, v.label): x for (s, v), x in zip(jobs, results) if x is not None}
    report.check("runs failed", len(jobs) - len(scores), "<=", 0)
    for v in VARIANTS:
        record_variant(report, v, [scores[s.name, v.label] for s in seqs if (s.name, v.label) in scores])
    for n in levels:
        length = float(np.mean([mean_track_length(tracks_csv(s, n, out)) for s in seqs]))
        report.record(f"{n} levels: mean track length", length, "higher", "images")
        report.note(f"{n} levels: {length:.1f} images per track on average")
    status = report.finish(out)
    table = f"\n{ate_table(seqs, scores)}\n"
    with open(out / "report.md", "a") as f:
        f.write(table)
    print(table)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
