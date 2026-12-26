"""Stage 3 comparison with OpenVIO (MIT): a monocular MSCKF like ours, with
SLAM landmarks and a landmark tracker, run unmodified on our sequences.

- Do its published numbers hold here? ATE after an SE(3) alignment against
  its paper (arXiv 2610.41671, Tables II and IV, monocular).
- How do the systems compare? ATE after our position + yaw alignment next to
  OpenVINS (stage3_baselines), visloc (stage3_visloc) and msckf_x without FEJ
  (stage3_real). The ratios use the time all four cover: OpenVIO writes poses
  only once it has initialized, OpenVINS starts late on the Machine Hall.

EuRoC and TUM-VI run with OpenVIO's own configs. UZH-FPV has no published
result and no config; msckf_gates.openvio_data derives one, untuned. EuRoC is
not a level field: msckf_x has ground-truth biases as its prior, visloc fixed
calibration biases, OpenVIO and OpenVINS none.

--set section.key=value overrides an OpenVIO option in every run, for example
--set estimator.max_landmarks=0; the published ATEs are then not checked.

Needs the OpenVIO clone in $MSCKF_OPENVIO (default ~/work/openvio), built:

    cmake -S . -B build -DTBB_FOUND=FALSE -DSUITESPARSE=OFF && cmake --build build -j8

Gated: no EuRoC or TUM-VI run fails or gets lost, and every published ATE is
reproduced within 10 % or 1 cm, whichever is larger. A miss is a finding about
the published numbers, not about msckf_x.
"""

import argparse
import math
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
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
    check_reproduction,
    common_span_row,
    git_version,
    record_scores,
    score,
    stamped_poses,
)
from msckf_gates.openvio_data import link_dataset, options, prepared_dir, uzh_settings
from msckf_gates.sequences import Sequence
from msckf_gates.stage3_real import on_disk, present

# Mono ATE RMSE (m, SE(3) alignment) of the paper, Tables II and IV; TUM-VI's magistrale is not in our benchmark.
PUBLISHED: dict[str, float] = {
    "euroc_MH_01_easy": 0.168, "euroc_MH_02_easy": 0.076, "euroc_MH_03_medium": 0.118,
    "euroc_MH_04_difficult": 0.110, "euroc_MH_05_difficult": 0.429, "euroc_V1_01_easy": 0.061,
    "euroc_V1_02_medium": 0.064, "euroc_V1_03_difficult": 0.060, "euroc_V2_01_easy": 0.076,
    "euroc_V2_02_medium": 0.067, "euroc_V2_03_difficult": 0.111,
    "tumvi_room1": 0.033, "tumvi_room2": 0.044, "tumvi_room3": 0.079,
    "tumvi_room4": 0.034, "tumvi_room5": 0.065, "tumvi_room6": 0.052,
    "tumvi_corridor1": 0.679, "tumvi_corridor2": 0.212, "tumvi_corridor3": 0.346,
    "tumvi_corridor4": 0.082, "tumvi_corridor5": 0.227,
    "tumvi_slides1": 0.261, "tumvi_slides2": 1.214, "tumvi_slides3": 0.446,
}  # fmt: skip


def openvio_dir() -> Path:
    return Path(os.environ.get("MSCKF_OPENVIO", Path.home() / "work" / "openvio"))


def openvio_tool() -> Path:
    binary = openvio_dir() / "build" / "bin" / "vio"
    if not binary.exists():
        raise SystemExit(f"{binary} not found; build it first (see {Path(__file__).name})")
    return binary


def prepare(seq: Sequence, out: Path) -> None:
    """Links the sequence and has OpenVIO's own script write its text files, once."""
    if (prepared_dir(seq) / "imu_data.csv").exists():
        return
    script = openvio_dir() / "scripts" / "python" / "prepare_asl_dataset.py"
    log = run([sys.executable, script, link_dataset(seq)], log=out / f"{seq.name}_prepare.log")
    if "skipped" in log:
        raise RuntimeError(log.strip())


def config_of(seq: Sequence) -> tuple[Path, dict[str, object]]:
    """OpenVIO's config file for the sequence and our settings on top of it."""
    configs = openvio_dir() / "config"
    if seq.name.startswith("euroc_"):
        return configs / "euroc.yaml", {}
    if seq.name.startswith("tumvi_"):
        return configs / "tum_vi.yaml", {}
    if seq.name.startswith("uzh_"):
        return configs / "tum_vi.yaml", uzh_settings(seq)
    raise ValueError(f"{seq.name}: no OpenVIO config")


def run_openvio(seq: Sequence, out: Path, overrides: list[str]) -> None:
    prepare(seq, out)
    d = out / seq.name
    d.mkdir(parents=True, exist_ok=True)
    for stale in ("est.txt", "run.log"):
        (d / stale).unlink(missing_ok=True)
    config, settings = config_of(seq)
    run([openvio_tool(), "odometry", "--dataset_path", prepared_dir(seq), "--config_path", config, "--output_path",
         d / "est.txt", *options(settings), *(f"--{o}" for o in overrides)], log=d / "run.log")  # fmt: skip


def require_complete(d: Path) -> None:
    """Raises unless the trajectory in d has one pose per image OpenVIO had a state for."""
    log = d / "run.log"
    summary = re.search(r"images_with_state=(\d+)", log.read_text()) if log.exists() else None
    if summary is None:
        raise RuntimeError(f"no run summary in {log}: the run did not finish")
    poses = len(stamped_poses(d / "est.txt"))
    if poses != int(summary[1]):
        raise RuntimeError(f"{poses} poses for {summary[1]} images in {d}")


def run_and_score(seq: Sequence, out: Path, args: argparse.Namespace) -> Scores | str:
    """The run's scores, or why it failed. With --reuse an existing trajectory is only scored."""
    d = out / seq.name
    try:
        if not (args.reuse and (d / "est.txt").exists()):
            run_openvio(seq, out, args.set)
        require_complete(d)
        return score(d / "est.txt", Reference(seq.gt, "euroc", "se3"), seq.gt)
    except RuntimeError as e:
        return str(e)


def start_s(seq: Sequence, out: Path) -> float:
    """Seconds from the first image to OpenVIO's first pose."""
    est = out / seq.name / "est.txt"
    poses = stamped_poses(est) if est.exists() else []
    images = (prepared_dir(seq) / "cam_timestamps.txt").read_text().split()
    return poses[0][0] - float(images[0]) if poses else math.nan


def whole_runs(seqs: list[Sequence], scores: dict[str, Scores], systems: list[System]) -> Comparison:
    headers = ["paper, SE(3)", "here, SE(3)", "starts at, s", *(f"{s.label}, pos+yaw" for s in systems)]
    rows = []
    for seq in seqs:
        se3 = scores[seq.name].se3_m if seq.name in scores else math.nan
        rows.append(
            [
                PUBLISHED.get(seq.name, math.nan),
                se3,
                start_s(seq, systems[0].root),
                *(s.ate(seq) if s is not systems[0] or seq.name in scores else math.nan for s in systems),
            ]
        )
    return Comparison(seqs, headers, rows)  # fmt: skip


def common_span(seqs: list[Sequence], systems: list[System], args: argparse.Namespace) -> Comparison:
    out = systems[0].root / "common_span"
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        rows = list(ex.map(lambda s: common_span_row(systems, s, out), seqs))
    return Comparison(seqs, [s.label for s in systems], rows)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--euroc", type=Path, default=large_data_dir() / "euroc")
    ap.add_argument("--tumvi", type=Path, default=data_dir() / "tumvi")
    ap.add_argument("--uzh-fpv", type=Path, default=large_data_dir() / "uzh_fpv")
    ap.add_argument("--only", default="", help="run sequences whose name contains this")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override an OpenVIO option")
    ap.add_argument("--workers", type=int, default=6, help="sequences at a time (OpenVIO uses 1-2 cores each)")
    ap.add_argument("--reuse", action="store_true", help="only score trajectories already in --out")
    ap.add_argument("--baselines", type=Path, default=gate_out("stage3_baselines"), help="stage3_baselines output")
    ap.add_argument("--visloc", type=Path, default=gate_out("stage3_visloc"), help="stage3_visloc output")
    ap.add_argument("--msckf", type=Path, default=gate_out("stage3_real"), help="stage3_real output")
    ap.add_argument("--out", default="stage3_openvio", help="gate_out subdirectory")
    return ap.parse_args()


def selected_sequences(report: GateReport, args: argparse.Namespace) -> list[Sequence]:
    uzh = present([args.uzh_fpv / f"{n}{UZH_SUFFIX}" for n in sequences.UZH_FPV], report, "UZH-FPV")
    seqs = [*sequences.euroc(args.euroc), *on_disk(sequences.tumvi(args.tumvi), report, "TUM-VI"),
            *sequences.uzh_fpv(uzh)]  # fmt: skip
    return [s for s in seqs if args.only in s.name]


def note_sources(report: GateReport, args: argparse.Namespace) -> None:
    report.note("OpenVIO: " + ("trajectories reused" if args.reuse else f"commit {git_version(openvio_dir())}"))
    if args.set:
        report.note(f"options overridden: {' '.join(args.set)}")
    report.note(f"OpenVINS from {args.baselines / 'openvins'}, visloc from {args.visloc}, msckf_x from {args.msckf}")


def check_runs(report: GateReport, results: dict[str, Scores | str], args: argparse.Namespace) -> dict[str, Scores]:
    """Gates the runs OpenVIO publishes results for; returns the scores of the runs that finished."""
    scores = {n: r for n, r in results.items() if isinstance(r, Scores)}
    for name, error in results.items():
        if isinstance(error, str):
            report.note(f"OpenVIO {name}: FAILED ({error})")
    bad = [n for n in results if not n.startswith("uzh_") and (n not in scores or scores[n].lost)]
    report.check("EuRoC and TUM-VI runs failed or lost", len(bad), "<=", 0)
    if not args.set:
        check_reproduction(report, scores, {n: ate for n, ate in PUBLISHED.items() if args.only in n})
    record_scores(report, "OpenVIO", scores)
    return scores


def main() -> int:
    args = parse_args()
    if not args.reuse:
        openvio_tool()
    out = gate_out(args.out)
    report = GateReport("Stage 3: OpenVIO mono on our sequences")
    note_sources(report, args)
    seqs = selected_sequences(report, args)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        results = list(ex.map(lambda s: run_and_score(s, out, args), seqs))
    scores = check_runs(report, {s.name: r for s, r in zip(seqs, results)}, args)
    systems = [System("OpenVIO", out), System("OpenVINS", args.baselines / "openvins"),
               System("visloc", args.visloc, trajectory="trajectory.tum"),
               System("msckf_x no FEJ", args.msckf, "_nofej")]  # fmt: skip
    common = common_span([s for s in seqs if s.name in scores], systems, args)
    common.note_ratios(report, [("OpenVIO / OpenVINS", 0, 1), ("OpenVIO / visloc", 0, 2), ("msckf_x / OpenVIO", 3, 0),
                                ("msckf_x / OpenVINS", 3, 1)])  # fmt: skip
    status = report.finish(out)
    with (out / "report.md").open("a") as f:
        f.write(f"\n## Whole runs\n\n{TABLE_NOTE}\n\n{whole_runs(seqs, scores, systems).table()}")
        f.write(f"\n## Over the time all systems cover (the ratios)\n\n{common.table()}")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
