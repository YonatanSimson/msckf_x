"""Stage 3 comparison with OpenVIO (MIT): a monocular MSCKF like ours, with
SLAM landmarks and a landmark tracker, run unmodified on our sequences.

- How do the systems compare? ATE after our position + yaw alignment next to
  OpenVINS (stage3_baselines), visloc (stage3_visloc) and msckf_x with its
  defaults and without FEJ (stage3_real). The ratios use the time all cover: OpenVIO writes poses
  only once it has initialized, OpenVINS starts late on the Machine Hall.
- Do its published numbers hold here? Its paper (arXiv 2610.41671, Tables II
  and IV, monocular, SE(3) alignment) reports medians of 3 to 5 runs with
  slightly changed noise or tracker settings. --paper-runs makes those runs
  (msckf_gates.openvio_runs) and checks our medians; a single run can differ
  from the median a lot and is not checked against it.

EuRoC and TUM-VI run with OpenVIO's own configs. UZH-FPV and LaMAria have no
published result and no config; msckf_gates.openvio_data derives them, untuned. visloc
has fixed calibration biases on EuRoC, the others start without knowing them.

--set section.key=value overrides an OpenVIO option in every run, for example
--set estimator.max_landmarks=0; use another --out for it.

Gated: no EuRoC or TUM-VI run fails or gets lost, every published sequence is
scored and, with --paper-runs, no varied run fails and the median ATE is
reproduced within 10 % or 1 cm, whichever is larger.
"""

import argparse
import math
import statistics
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from msckf_gates import sequences
from msckf_gates.common import GateReport, data_dir, gate_out, large_data_dir
from msckf_gates.comparison import (
    TABLE_NOTE,
    UZH_SUFFIX,
    Comparison,
    Scores,
    System,
    check_reproduction,
    check_scored,
    common_span_row,
    git_version,
    record_scores,
    stamped_poses,
)
from msckf_gates.openvio_runs import (
    Run,
    image_times,
    openvio_dir,
    paper_variants,
    prepared,
    require_build,
    run_and_score,
)
from msckf_gates.sequences import Sequence
from msckf_gates.stage3_real import on_disk, present

# Label, numerator and denominator column (compared_systems) of the reported ratios.
RATIOS = [("OpenVIO / OpenVINS", 0, 1), ("OpenVIO / visloc", 0, 2), ("msckf_x / OpenVIO", 3, 0),
          ("msckf_x / OpenVINS", 3, 1)]  # fmt: skip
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


def start_s(seq: Sequence, out: Path) -> float:
    """Seconds from the first image to OpenVIO's first pose."""
    with prepared(seq, out / seq.name / "prepare.log"):
        return stamped_poses(out / seq.name / "est.txt")[0][0] - image_times(seq)[0]


def whole_runs(seqs: list[Sequence], medians: dict[str, float], systems: list[System]) -> Comparison:
    headers = ["paper median, SE(3)", "median here, SE(3)", "starts at, s", *(f"{s.label}, pos+yaw" for s in systems)]
    rows = []
    for seq in seqs:
        ates = [s.ate(seq) for s in systems]
        start = math.nan if math.isnan(ates[0]) else start_s(seq, systems[0].root)
        rows.append([PUBLISHED.get(seq.name, math.nan), medians.get(seq.name, math.nan), start, *ates])
    return Comparison(seqs, headers, rows)


def paper_medians(report: GateReport, runs: list[Run], args: argparse.Namespace) -> dict[str, float]:
    """Median SE(3) ATE per sequence over its runs; a failed run is noted and counts as infinite."""
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        results = list(ex.map(lambda r: run_and_score(r, args.reuse or not r.overrides), runs))
    ates: dict[str, list[float]] = {}
    for r, result in zip(runs, results):
        if isinstance(result, str):
            report.note(f"OpenVIO {r.seq.name} with {' '.join(r.overrides)}: FAILED ({result})")
        ates.setdefault(r.seq.name, []).append(result.se3_m if isinstance(result, Scores) else math.inf)
    report.check("paper runs failed", sum(isinstance(result, str) for result in results), "<=", 0)
    return {name: statistics.median(values) for name, values in ates.items()}


def paper_runs(seqs: list[Sequence], args: argparse.Namespace) -> list[Run]:
    """All runs behind the paper's medians; the unchanged ones are those already made for the comparison."""
    out = gate_out(args.out)
    varied = [Run(s, out / "paper_runs" / str(k), v) for s in seqs for k, v in enumerate(paper_variants(s), 1)]
    return [*(Run(s, out) for s in seqs), *varied]


def common_span(report: GateReport, seqs: list[Sequence], systems: list[System]) -> Comparison:
    out = systems[0].root / "common_span"
    rows = []
    for seq in seqs:
        try:
            rows.append(common_span_row(systems, seq, out))
        except (RuntimeError, OSError, ValueError) as e:
            report.note(f"{seq.name}: no common-span ATE ({e})")
            rows.append([math.nan] * len(systems))
    return Comparison(seqs, [s.label for s in systems], rows)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--euroc", type=Path, default=large_data_dir() / "euroc")
    ap.add_argument("--tumvi", type=Path, default=data_dir() / "tumvi")
    ap.add_argument("--uzh-fpv", type=Path, default=large_data_dir() / "uzh_fpv")
    ap.add_argument("--lamaria", type=Path, default=large_data_dir() / "lamaria" / "training")
    ap.add_argument("--lamaria-rectified", type=Path, default=large_data_dir() / "lamaria" / "rectified")
    ap.add_argument("--long-lamaria", action="store_true", help="also LaMAria R_04 to R_13, rectified")
    ap.add_argument("--only", default="", help="run sequences whose name contains this")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override an OpenVIO option")
    ap.add_argument("--paper-runs", action="store_true", help="also make the paper's varied runs and gate the medians")
    ap.add_argument("--workers", type=int, default=6, help="sequences at a time (OpenVIO uses 1-2 cores each)")
    ap.add_argument(
        "--reuse", action="store_true", help="keep the trajectories already in --out, make the missing ones"
    )
    ap.add_argument("--baselines", type=Path, default=gate_out("stage3_baselines"), help="stage3_baselines output")
    ap.add_argument("--visloc", type=Path, default=gate_out("stage3_visloc"), help="stage3_visloc output")
    ap.add_argument("--msckf", type=Path, default=gate_out("stage3_real"), help="stage3_real output")
    ap.add_argument("--out", default="stage3_openvio", help="gate_out subdirectory, for one process at a time")
    args = ap.parse_args()
    if args.set and args.paper_runs:
        ap.error("--paper-runs checks the released configs; it does not combine with --set")
    return args


def selected_sequences(report: GateReport, args: argparse.Namespace) -> list[Sequence]:
    uzh = present([args.uzh_fpv / f"{n}{UZH_SUFFIX}" for n in sequences.UZH_FPV], report, "UZH-FPV")
    lamaria = present([args.lamaria / n for n in sequences.LAMARIA], report, "LaMAria")
    names = [*sequences.LAMARIA, *(sequences.LAMARIA_LONG if args.long_lamaria else [])]
    rectified = present([args.lamaria_rectified / n for n in names], report, "LaMAria rectified")
    seqs = [*sequences.euroc(args.euroc), *on_disk(sequences.tumvi(args.tumvi), report, "TUM-VI"),
            *sequences.uzh_fpv(uzh), *sequences.converted("lamaria", lamaria),
            *sequences.lamaria_rectified(rectified)]  # fmt: skip
    return [s for s in seqs if args.only in s.name]


def note_sources(report: GateReport, args: argparse.Namespace) -> None:
    report.note(f"OpenVIO: commit {git_version(openvio_dir())}{', trajectories in --out kept' if args.reuse else ''}")
    if not args.paper_runs:
        report.note("published ATEs not checked: that takes --paper-runs")
    if args.set:
        report.note(f"options overridden: {' '.join(args.set)}")
    report.note(f"OpenVINS from {args.baselines / 'openvins'}, visloc from {args.visloc}, msckf_x from {args.msckf}")


def check_runs(report: GateReport, results: dict[str, Scores | str], args: argparse.Namespace) -> dict[str, Scores]:
    """Gates the runs OpenVIO publishes results for; returns the scores of the runs that finished."""
    scores = {n: r for n, r in results.items() if isinstance(r, Scores)}
    for name, error in results.items():
        if isinstance(error, str):
            report.note(f"OpenVIO {name}: FAILED ({error})")
    bad = [n for n in results if n.startswith(("euroc_", "tumvi_")) and (n not in scores or scores[n].lost)]
    report.check("EuRoC and TUM-VI runs failed or lost", len(bad), "<=", 0)
    check_scored(report, scores, [n for n in PUBLISHED if args.only in n])
    record_scores(report, "OpenVIO", scores)
    return scores


def compared_systems(args: argparse.Namespace) -> list[System]:
    return [
        System("OpenVIO", gate_out(args.out)),
        System("OpenVINS", args.baselines / "openvins"),
        System("visloc", args.visloc, trajectory="trajectory.tum"),
        System("msckf_x", args.msckf, "_fej"),
        System("msckf_x no FEJ", args.msckf, "_nofej"),
    ]


def run_all(
    report: GateReport, seqs: list[Sequence], args: argparse.Namespace
) -> tuple[list[Sequence], dict[str, float]]:
    """Runs and gates everything; returns the scored sequences and, with --paper-runs, the medians of those runs."""
    runs = [Run(s, gate_out(args.out), tuple(args.set)) for s in seqs]
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        results = list(ex.map(lambda r: run_and_score(r, args.reuse), runs))
    scores = check_runs(report, {s.name: r for s, r in zip(seqs, results)}, args)
    scored = [s for s in seqs if s.name in scores]
    if not args.paper_runs:
        return scored, {}
    medians = paper_medians(report, paper_runs([s for s in scored if s.name in PUBLISHED], args), args)
    check_reproduction(report, medians, PUBLISHED)
    return scored, medians


def main() -> int:
    args = parse_args()
    require_build()
    out, systems = gate_out(args.out), compared_systems(args)
    report = GateReport("Stage 3: OpenVIO mono on our sequences")
    note_sources(report, args)
    seqs, medians = run_all(report, selected_sequences(report, args), args)
    common = common_span(report, seqs, systems)
    common.note_ratios(report, RATIOS)
    status = report.finish(out)
    with (out / "report.md").open("a") as f:
        f.write(f"\n## Whole runs\n\n{TABLE_NOTE}\n\n{whole_runs(seqs, medians, systems).table()}")
        f.write(f"\n## Over the time all systems cover (the ratios)\n\n{common.table()}")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
