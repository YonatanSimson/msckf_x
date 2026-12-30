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
onto the IMU clock; only the SE(3) score uses that one. LaMAria uses the pinhole
images with visloc's larger window and its EuRoC IMU noise (with a rectified IMU,
a tighter gyroscope bias), as its LaMAria docs advise; they publish no single-camera ATE for these sequences.

The ratios are indicative on EuRoC: each system is scored over the span it ran,
and stage3_baselines starts OpenVINS 15-40 s late on the Machine Hall. visloc
uses fixed calibration biases, the others start without knowing them.

Needs the visloc-rs clone in $MSCKF_VISLOC (default ~/work/visloc-rs), built:

    cargo build --locked --profile release-rt --example basalt_euroc_vio_demo

Gated: every run finishes, every documented sequence (matching --only) is
scored, and every documented ATE is reproduced within 10 % or 1 cm, whichever
is larger. A failed reproduction is a finding about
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

from msckf_gates import sequences
from msckf_gates.common import GateReport, data_dir, gate_out, large_data_dir, run
from msckf_gates.comparison import (
    TABLE_NOTE,
    UZH_SUFFIX,
    Comparison,
    Reference,
    Scores,
    System,
    ate_or_lost,
    check_reproduction,
    check_scored,
    clear_run,
    git_version,
    record_scores,
    score,
)
from msckf_gates.sequences import Sequence
from msckf_gates.stage3_baselines import euroc_dir
from msckf_gates.stage3_real import on_disk, present
from uzh_fpv_to_euroc import calibration_dir

STATIC_START: dict[str, float] = {"config.vio_init_accel_average_s": 0.5}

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


def visloc_dir() -> Path:
    return Path(os.environ.get("MSCKF_VISLOC", Path.home() / "work" / "visloc-rs"))


RECTIFIED_GYRO_BIAS_STD = 1e-7  # rad/s^2/sqrt(Hz); visloc's default with a rectified IMU, tuned on LaMAria
LAMARIA_CONFIGS = visloc_dir() / "configs" / "basalt" / "variants" / "lamaria"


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
    if seq.name.startswith("lamaria_") and not seq.name.startswith("lamaria_fisheye_"):
        calibration = data_dir() / "lamaria_visloc" / f"{seq.name}.json"
        return Recipe(data, calibration, LAMARIA_CONFIGS / "euroc_config_big_window.json", {}, (), seq.gt, "euroc")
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


def write_lamaria_calibration(seq: Sequence) -> None:
    """visloc's calibration of R_01_easy with the sequence's cameras; a pinhole is a Double Sphere of xi = alpha = 0."""
    calibration = json.loads((LAMARIA_CONFIGS / "R_01_easy_calib_variantA_default_noise.json").read_text())
    data = euroc_dir(seq)
    cameras = json.loads((data / "pinhole_calibrations" / f"{data.name}.json").read_text())
    for i, name in enumerate(("cam0", "cam1")):
        camera, pose = cameras[name], cameras[name]["T_b_s"]
        value = calibration["value0"]
        value["intrinsics"][i]["intrinsics"].update(zip(("fx", "fy", "cx", "cy"), camera["params"]))
        value["resolution"][i] = [camera["resolution"]["width"], camera["resolution"]["height"]]
        value["T_imu_cam"][i] = dict(zip(("px", "py", "pz", "qx", "qy", "qz", "qw"), [*pose["tvec"], *pose["qvec"]]))
    if seq.name.startswith("lamaria_rectified_"):
        calibration["value0"]["gyro_bias_std"] = [RECTIFIED_GYRO_BIAS_STD] * 3
    path = recipe_of(seq).calibration
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(calibration, indent=2) + "\n")


def write_config(recipe: Recipe, path: Path) -> None:
    config = json.loads(recipe.config.read_text())
    config["value0"].update(recipe.overrides)
    path.write_text(json.dumps(config, indent=2) + "\n")


def run_visloc(seq: Sequence, out: Path, threads: int) -> None:
    recipe, d = recipe_of(seq), out / seq.name
    d.mkdir(parents=True, exist_ok=True)
    clear_run(d, ["trajectory.tum", "summary.txt"])
    if seq.name.startswith("uzh_"):
        convert_uzh(seq, out)
    if seq.name.startswith("lamaria_"):
        write_lamaria_calibration(seq)
    write_config(recipe, d / "config.json")
    run([visloc_demo(), "--euroc-dir", recipe.dataset, "--calibration", recipe.calibration, "--config",
         d / "config.json", "--mono", *recipe.flags, "--threads", threads, "--no-trace", "--no-marg-data",
         "--out-dir", d], log=d / "run.log")  # fmt: skip


def require_complete(d: Path) -> None:
    """Raises unless the trajectory in d has one pose per frame visloc processed."""
    summary = d / "summary.txt"
    if not summary.exists():
        raise RuntimeError(f"{summary} is missing: the run did not finish")
    fields = dict(line.split("=", 1) for line in summary.read_text().splitlines() if "=" in line)
    poses = sum(not line.startswith("#") for line in (d / "trajectory.tum").read_text().splitlines())
    if poses != int(fields["frames_processed"]):
        raise RuntimeError(f"{poses} poses for {fields['frames_processed']} frames in {d}")


def run_and_score(seq: Sequence, out: Path, args: argparse.Namespace) -> Scores | str:
    """The run's scores, or why it failed. With --reuse an existing trajectory is only scored."""
    recipe, d = recipe_of(seq), out / seq.name
    est = d / "trajectory.tum"
    try:
        if not (args.reuse and est.exists()):
            run_visloc(seq, out, args.threads)
        require_complete(d)
        return score(est, Reference(recipe.gt, recipe.gt_format, "se3"), seq.gt)
    except RuntimeError as e:
        return str(e)


def comparison(seqs: list[Sequence], scores: dict[str, Scores], args: argparse.Namespace) -> Comparison:
    others = [
        System("OpenVINS", args.baselines / "openvins"),
        System("msckf_x", args.msckf, "_fej"),
        System("msckf_x no FEJ", args.msckf, "_nofej"),
    ]
    headers = ["visloc docs, SE(3)", "visloc here, SE(3)", "visloc, pos+yaw", *(f"{o.label}, pos+yaw" for o in others)]
    rows = []
    for s in seqs:
        v = scores.get(s.name)
        ours = [v.se3_m, ate_or_lost(v.posyaw_m, v.length_m)] if v else [math.nan, math.nan]
        rows.append([PUBLISHED.get(s.name, math.nan), *ours, *(o.ate(s) for o in others)])
    return Comparison(seqs, headers, rows)


def note_sources(report: GateReport, args: argparse.Namespace) -> None:
    report.note("visloc: " + ("trajectories reused" if args.reuse else f"commit {git_version(visloc_dir())}"))
    report.note(f"OpenVINS from {args.baselines / 'openvins'}, msckf_x from {args.msckf}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--euroc", type=Path, default=large_data_dir() / "euroc")
    ap.add_argument("--tumvi", type=Path, default=data_dir() / "tumvi")
    ap.add_argument("--uzh-fpv", type=Path, default=large_data_dir() / "uzh_fpv")
    ap.add_argument("--lamaria", type=Path, default=large_data_dir() / "lamaria" / "training")
    ap.add_argument("--lamaria-rectified", type=Path, default=large_data_dir() / "lamaria" / "rectified")
    ap.add_argument("--long-lamaria", action="store_true", help="also LaMAria R_04 to R_13, rectified")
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


def selected_sequences(report: GateReport, args: argparse.Namespace) -> list[Sequence]:
    uzh = present([args.uzh_fpv / f"{n}{UZH_SUFFIX}" for n in sequences.UZH_FPV], report, "UZH-FPV")
    lamaria = present([args.lamaria / n for n in sequences.LAMARIA], report, "LaMAria")
    names = [*sequences.LAMARIA, *(sequences.LAMARIA_LONG if args.long_lamaria else [])]
    rectified = present([args.lamaria_rectified / n for n in names], report, "LaMAria rectified")
    seqs = [*sequences.euroc(args.euroc), *on_disk(sequences.tumvi(args.tumvi), report, "TUM-VI"),
            *sequences.uzh_fpv(uzh), *sequences.converted("lamaria", lamaria),
            *sequences.lamaria_rectified(rectified)]  # fmt: skip
    return [s for s in seqs if args.only in s.name]


def main() -> int:
    args = parse_args()
    if not args.reuse:
        visloc_demo()
    out = gate_out(args.out)
    report = GateReport("Stage 3: visloc-rs mono VIO on our sequences")
    note_sources(report, args)
    seqs = selected_sequences(report, args)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        results = list(ex.map(lambda s: run_and_score(s, out, args), seqs))
    failures = {s.name: r for s, r in zip(seqs, results) if isinstance(r, str)}
    scores = {s.name: r for s, r in zip(seqs, results) if isinstance(r, Scores)}
    for name, error in failures.items():
        report.note(f"visloc {name}: FAILED ({error})")
    report.check("visloc runs failed", len(failures), "<=", 0)
    published = {n: ate for n, ate in PUBLISHED.items() if args.only in n}
    check_scored(report, scores, list(published))
    check_reproduction(report, {n: s.se3_m for n, s in scores.items()}, published)
    record_scores(report, "visloc", scores)
    compared = comparison(seqs, scores, args)
    compared.note_ratios(
        report, [("visloc / OpenVINS", 2, 3), ("msckf_x / visloc", 4, 2), ("msckf_x / OpenVINS", 4, 3)]
    )
    status = report.finish(out)
    with (out / "report.md").open("a") as f:
        f.write(f"\n{TABLE_NOTE}\n\n{compared.table()}")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
