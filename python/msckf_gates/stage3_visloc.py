"""Stage 3 comparison with visloc-rs (MIT / Apache-2.0): its monocular-inertial
VIO, a Rust port of Basalt, run on our real-data sequences.

Two questions, two scores per run (tools/msckf_eval):

- Do visloc's published numbers hold here? ATE after an SE(3) alignment, as
  its docs report it, against its documented value (PUBLISHED).
- How does msckf_x compare? ATE after our position + yaw alignment, next to
  OpenVINS (stage3_baselines) and msckf_x without FEJ (stage3_real), read from
  the same output root when present.

Each dataset runs with visloc's documented recipe (docs/mono_inertial_vio.md,
docs/uzh_fpv_drone_racing.md): camera 0, VIO only, no mapper or loop closure.
UZH-FPV goes through visloc's own converter (Double Sphere images, its IMU
noise), cached in <MSCKF_DATA>/uzh_fpv_visloc. It also moves the ground truth
onto the IMU clock; only the SE(3) score uses that one.

Needs the visloc-rs clone in $MSCKF_VISLOC (default ~/work/visloc-rs), built:

    cargo build --locked --profile release-rt --example basalt_euroc_vio_demo

Gated: every run finishes, and every documented ATE is reproduced within
10 % or 1 cm, whichever is larger. A failed reproduction is a finding about
the published numbers, not about msckf_x.
"""

import argparse
import json
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from msckf_gates import sequences
from msckf_gates.common import GateReport, data_dir, fnum, gate_out, large_data_dir, read_csv, run, tool
from msckf_gates.sequences import Sequence
from msckf_gates.stage3_baselines import euroc_dir
from msckf_gates.stage3_real import MAX_ATE_FRACTION, on_disk, present
from uzh_fpv_to_euroc import calibration_dir

UZH_SUFFIX = "_snapdragon_with_gt"
STATIC_START: dict[str, float] = {"config.vio_init_accel_average_s": 0.5}
RELATIVE_TOLERANCE = 0.10
ABSOLUTE_TOLERANCE_M = 0.01

# Mono ATE RMSE (m, SE(3) alignment) from visloc's docs at commit 3adb70a9: EuRoC
# "0.5 s mean", TUM-VI "Mono ATE", UZH-FPV static start with --static-hold.
PUBLISHED: dict[str, float] = {
    "euroc_MH_01_easy": 0.072, "euroc_MH_02_easy": 0.092, "euroc_MH_03_medium": 0.087,
    "euroc_MH_04_difficult": 0.169, "euroc_MH_05_difficult": 0.191, "euroc_V1_01_easy": 0.047,
    "euroc_V1_02_medium": 0.057, "euroc_V1_03_difficult": 0.086, "euroc_V2_01_easy": 0.052,
    "euroc_V2_02_medium": 0.122, "euroc_V2_03_difficult": 0.828,
    "tumvi_room1": 0.094, "tumvi_room2": 0.084, "tumvi_room3": 0.128,
    "tumvi_room4": 0.046, "tumvi_room5": 0.185, "tumvi_room6": 0.021,
    **{f"uzh_{name}{UZH_SUFFIX}": ate for name, ate in {
        "indoor_forward_3": 0.16, "indoor_forward_5": 0.09, "indoor_forward_6": 0.13, "indoor_forward_7": 0.20,
        "indoor_forward_9": 0.20, "indoor_forward_10": 0.26, "indoor_45_2": 0.64, "indoor_45_4": 0.37,
        "indoor_45_9": 0.35, "indoor_45_12": 0.40, "indoor_45_13": 0.37, "indoor_45_14": 0.41,
        "outdoor_forward_1": 0.40, "outdoor_forward_3": 0.65, "outdoor_forward_5": 0.50, "outdoor_45_1": 0.40,
    }.items()},
}  # fmt: skip


@dataclass(frozen=True)
class Recipe:
    """How visloc's docs run one sequence."""

    dataset: Path  # EuRoC layout visloc reads
    calibration: Path
    config: Path
    overrides: dict[str, float]  # config values the docs set on top of the file
    flags: tuple[str, ...]
    gt: Path  # ground truth of the SE(3) score
    gt_format: str


@dataclass(frozen=True)
class Scores:
    se3_m: float
    posyaw_m: float
    length_m: float

    @property
    def lost(self) -> bool:
        return not self.posyaw_m <= MAX_ATE_FRACTION * self.length_m


def visloc_dir() -> Path:
    return Path(os.environ.get("MSCKF_VISLOC", Path.home() / "work" / "visloc-rs"))


def visloc_demo() -> Path:
    demo = visloc_dir() / "target" / "release-rt" / "examples" / "basalt_euroc_vio_demo"
    if not demo.exists():
        raise SystemExit(f"{demo} not found; build it first (see {Path(__file__).name})")
    return demo


def recipe_of(seq: Sequence) -> Recipe:
    root, data = visloc_dir(), euroc_dir(seq)
    configs = root / "configs" / "basalt"
    if seq.name.startswith("euroc_"):
        calibration = root / "benchmarks" / "basalt" / "release_inputs" / "euroc_ds_calib.json"
        return Recipe(data, calibration, configs / "euroc_config.json", STATIC_START, (), seq.gt, "euroc")
    if seq.name.startswith("tumvi_"):
        tumvi = configs / "tumvi"
        calibration = tumvi / "tumvi_512_ds_calib.json"
        return Recipe(data, calibration, tumvi / "tumvi_512_config.json", {}, (), seq.gt, "euroc")
    if seq.name.startswith("uzh_"):
        converted = data_dir() / "uzh_fpv_visloc" / data.name
        config = configs / "variants" / "uzhfpv" / "fpv_static_start_config.json"
        gt = converted / "gt_base.tum"
        return Recipe(converted, converted / "calibration.json", config, {}, ("--static-hold",), gt, "tum")
    raise ValueError(f"{seq.name}: visloc documents no mono recipe")


def convert_uzh(seq: Sequence, out: Path) -> None:
    """Runs visloc's converter once per flight; extrinsics.json is the last file it writes."""
    recipe = recipe_of(seq)
    if (recipe.dataset / "extrinsics.json").exists():
        return
    flight = euroc_dir(seq)
    run([sys.executable, visloc_dir() / "scripts" / "uzhfpv_to_euroc.py", "--sequence", flight,
         "--calib", calibration_dir(flight), "--out", recipe.dataset, "--workers", 2],
        log=out / f"{seq.name}_convert.log")  # fmt: skip


def write_config(recipe: Recipe, path: Path) -> None:
    config = json.loads(recipe.config.read_text())
    config["value0"].update(recipe.overrides)
    path.write_text(json.dumps(config, indent=2) + "\n")


def evaluate(gt: tuple[Path, str], est: Path, align: str, out: Path) -> dict[str, str]:
    """The msckf_eval metrics of est against gt (path, format)."""
    run([tool("msckf_eval"), "--gt", gt[0], "--gt-format", gt[1], "--est", est, "--align", align, "--out", out],
        log=out.parent / f"{out.name}.log")  # fmt: skip
    metrics = read_csv(out / "metrics.csv")[0]
    if metrics["error"]:
        raise RuntimeError(f"msckf_eval: {metrics['error']}")
    return metrics


def run_visloc(seq: Sequence, out: Path, threads: int) -> None:
    if seq.name.startswith("uzh_"):
        convert_uzh(seq, out)
    recipe, d = recipe_of(seq), out / seq.name
    d.mkdir(parents=True, exist_ok=True)
    write_config(recipe, d / "config.json")
    run([visloc_demo(), "--euroc-dir", recipe.dataset, "--calibration", recipe.calibration, "--config",
         d / "config.json", "--mono", *recipe.flags, "--threads", threads, "--no-trace", "--no-marg-data",
         "--out-dir", d], log=d / "run.log")  # fmt: skip


def run_and_score(seq: Sequence, out: Path, args: argparse.Namespace) -> Scores | str:
    """The run's scores, or why it failed. With --reuse an existing trajectory is only scored."""
    recipe, d = recipe_of(seq), out / seq.name
    est = d / "trajectory.tum"
    try:
        if not (args.reuse and est.exists()):
            run_visloc(seq, out, args.threads)
        se3 = evaluate((recipe.gt, recipe.gt_format), est, "se3", d / "eval_se3")
        posyaw = evaluate((seq.gt, "euroc"), est, "posyaw", d / "eval")
    except RuntimeError as e:
        return str(e)
    return Scores(fnum(se3["ate_rmse_m"]), fnum(posyaw["ate_rmse_m"]), fnum(posyaw["length_m"]))


def reproduced(ours: float, published: float) -> bool:
    return abs(ours - published) <= max(ABSOLUTE_TOLERANCE_M, RELATIVE_TOLERANCE * published)


def ate_of(metrics_csv: Path) -> float:
    """Position + yaw ATE of another system's scored run, NaN when absent, failed or lost."""
    if not metrics_csv.exists():
        return math.nan
    m = read_csv(metrics_csv)[0]
    ate = fnum(m["ate_rmse_m"])
    return ate if ate <= MAX_ATE_FRACTION * fnum(m["length_m"]) else math.nan


def cell(ate: float) -> str:
    return "-" if math.isnan(ate) else f"{ate:.3f}"


def comparison(seqs: list[Sequence], scores: dict[str, Scores], args: argparse.Namespace) -> list[list[float]]:
    """Per sequence: visloc documented, visloc SE(3), then position + yaw of visloc, OpenVINS and msckf_x."""
    rows = []
    for s in seqs:
        v = scores.get(s.name)
        rows.append([
            PUBLISHED.get(s.name, math.nan),
            v.se3_m if v else math.nan,
            v.posyaw_m if v and not v.lost else math.nan,
            ate_of(args.baselines / "openvins" / s.name / "eval" / "metrics.csv"),
            ate_of(args.msckf / f"{s.name}_nofej" / "eval" / "metrics.csv"),
        ])  # fmt: skip
    return rows


def table(seqs: list[Sequence], rows: list[list[float]]) -> str:
    lines = ["| Sequence | visloc docs, SE(3) | visloc here, SE(3) | visloc, pos+yaw | OpenVINS, pos+yaw "
             "| msckf_x no FEJ, pos+yaw |", "| --- | ---: | ---: | ---: | ---: | ---: |"]  # fmt: skip
    lines += [f"| {s.name.removesuffix(UZH_SUFFIX)} | " + " | ".join(map(cell, r)) + " |" for s, r in zip(seqs, rows)]
    return "\n".join(lines) + "\n"


def geometric_mean_ratio(rows: list[list[float]], numerator: int, denominator: int) -> tuple[float, int]:
    """Geometric mean of one column over another, and the sequences both have."""
    pairs = [(r[numerator], r[denominator]) for r in rows]
    logs = [math.log(a / b) for a, b in pairs if not math.isnan(a) and not math.isnan(b)]
    return (float(np.exp(np.mean(logs))), len(logs)) if logs else (math.nan, 0)


def record_scores(report: GateReport, scores: dict[str, Scores]) -> None:
    for name, s in scores.items():
        report.record(f"visloc {name}: ATE RMSE, SE(3)", s.se3_m, "lower", "m")
        report.record(f"visloc {name}: ATE RMSE", s.posyaw_m, "lower", "m")
        if s.lost:
            report.note(f"visloc {name}: LOST, ATE {s.posyaw_m:.2f} m over {s.length_m:.0f} m")


def check_reproduction(report: GateReport, scores: dict[str, Scores]) -> None:
    documented = {n: s.se3_m for n, s in scores.items() if n in PUBLISHED}
    off = [n for n, ate in documented.items() if not reproduced(ate, PUBLISHED[n])]
    for n in off:
        report.note(f"not reproduced: {n}, docs {PUBLISHED[n]:.3f} m, here {documented[n]:.3f} m")
    report.check(f"documented ATEs not reproduced, of {len(documented)}", len(off), "<=", 0)


def note_ratios(report: GateReport, seqs: list[Sequence], rows: list[list[float]]) -> None:
    for prefix in ("euroc_", "tumvi_", "uzh_", ""):
        subset = [r for s, r in zip(seqs, rows) if s.name.startswith(prefix)]
        for label, a, b in (("visloc / OpenVINS", 2, 3), ("msckf_x / visloc", 4, 2), ("msckf_x / OpenVINS", 4, 3)):
            ratio, n = geometric_mean_ratio(subset, a, b)
            if n:
                report.note(f"{prefix.rstrip('_') or 'all'}: {label} ATE {ratio:.2f}x, geometric mean of {n}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--euroc", type=Path, default=large_data_dir() / "euroc")
    ap.add_argument("--tumvi", type=Path, default=data_dir() / "tumvi")
    ap.add_argument("--uzh-fpv", type=Path, default=large_data_dir() / "uzh_fpv")
    ap.add_argument("--only", default="", help="run sequences whose name contains this")
    ap.add_argument("--workers", type=int, default=8, help="sequences at a time")
    ap.add_argument(
        "--threads", type=int, default=1, help="visloc threads per sequence (the result does not depend on it)"
    )
    ap.add_argument("--reuse", action="store_true", help="only score trajectories already in --out")
    ap.add_argument("--baselines", type=Path, default=gate_out("stage3_baselines"), help="stage3_baselines output")
    ap.add_argument("--msckf", type=Path, default=gate_out("stage3_real"), help="stage3_real output")
    ap.add_argument("--out", default="stage3_visloc", help="gate_out subdirectory")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    out = gate_out(args.out)
    report = GateReport("Stage 3: visloc-rs mono VIO on our sequences")
    uzh = present([args.uzh_fpv / f"{n}{UZH_SUFFIX}" for n in sequences.UZH_FPV], report, "UZH-FPV")
    seqs = [*sequences.euroc(args.euroc), *on_disk(sequences.tumvi(args.tumvi), report, "TUM-VI"),
            *sequences.uzh_fpv(uzh)]  # fmt: skip
    seqs = [s for s in seqs if args.only in s.name]
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        results = list(ex.map(lambda s: run_and_score(s, out, args), seqs))
    failures = {s.name: r for s, r in zip(seqs, results) if isinstance(r, str)}
    scores = {s.name: r for s, r in zip(seqs, results) if isinstance(r, Scores)}
    for name, error in failures.items():
        report.note(f"visloc {name}: FAILED ({error})")
    report.check("visloc runs failed", len(failures), "<=", 0)
    check_reproduction(report, scores)
    record_scores(report, scores)
    rows = comparison(seqs, scores, args)
    note_ratios(report, seqs, rows)
    status = report.finish(out)
    with (out / "report.md").open("a") as f:
        f.write("\nATE RMSE in m; - means not run, failed or lost.\n\n" + table(seqs, rows))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
