"""Stage 3 study: how much of the EuRoC gap to OpenVINS each suspect explains.

Runs tools/msckf_run on the EuRoC sequences with every combination of
  start  our initialization, or EuRoC's ground-truth state at the same time;
  FEJ    off, on;
  ZUPT   the zero-velocity update off, on.
--noise sets the filter's noise in all of them: the initialization's inflated
one (IMU x4, 2 px) or the calibrated densities and 1 px. --bias sets the prior biases our
initialization starts from: "gt" (as every EuRoC gate: a prior calibration)
tests its attitude and velocity only, "zero" the whole initialization, and
"uncalibrated" the same with bias sigmas that admit an uncalibrated IMU. The
tracks (cached by the Stage 1b gate) and the initialization's own noise never
change, so each factor is seen alone.

Reports the ATE RMSE per run, the geometric mean over EuRoC of its ratio to
OpenVINS's published mono ATE (a diverged run counts with the ATE at which a
run is called diverged, so every variant is averaged over the same
sequences: with divergences the ratio is a lower bound), and our
initialization's errors next to its sigmas, against the first ground-truth
state after it (init_gt_gap_s later). A study: its one check is that every run
finished, diverged or not.
"""

import argparse
import itertools
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from msckf_gates import baselines, sequences
from msckf_gates.common import FEJ_ONLY, GateReport, fnum, gate_out, large_data_dir, read_csv, run, tool
from msckf_gates.sequences import Sequence
from msckf_gates.stage3_real import MAX_ATE_FRACTION, score_trajectory

NOISE: dict[str, list[str]] = {
    "inflated": [],
    "nominal": ["--filter-imu-noise-scale", "1", "--filter-pixel-sigma", "1"],
}

BIAS: dict[str, list[str]] = {
    "gt": ["--bias", "gt"],
    "zero": ["--bias", "zero", "--gyro-bias-sigma", "0.005", "--acc-bias-sigma", "0.05"],  # as sure as a calibration
    "uncalibrated": ["--bias", "zero", "--gyro-bias-sigma", "0.1", "--acc-bias-sigma", "0.1"],
}


@dataclass(frozen=True)
class Variant:
    init: str  # msckf_run --init: "estimate" or "gt"
    fej: bool
    zupt: bool

    @property
    def label(self) -> str:
        return f"{self.init}_{'fej' if self.fej else 'nofej'}_{'zupt' if self.zupt else 'nozupt'}"

    @property
    def options(self) -> list[str]:
        return ["--init", self.init, *(FEJ_ONLY if self.fej else ["--no-fej"]), *([] if self.zupt else ["--no-zupt"])]


@dataclass(frozen=True)
class Score:
    ate_m: float  # RMSE, capped at the divergence threshold when diverged
    diverged: bool


Scores = dict[tuple[str, Variant], Score]  # by sequence name and variant
VARIANTS: list[Variant] = [
    Variant(init, fej, zupt) for zupt, fej, init in itertools.product((False, True), (False, True), ("estimate", "gt"))
]


def run_variant(seq: Sequence, variant: Variant, options: list[str], out: Path) -> Score:
    """Runs the filter and scores it. Raises when a tool fails."""
    d = out / f"{seq.name}_{variant.label}"
    run([tool("msckf_run"), *seq.cam, "--tracks", sequences.tracks_csv(seq), "--imu-yaml", seq.imu_yaml, "--gt", seq.gt,
         *seq.noise, *variant.options, *options, "--out", d], log=f"{d}.log")  # fmt: skip
    score_trajectory(seq, d)
    metrics = read_csv(d / "eval" / "metrics.csv")[0]
    limit = MAX_ATE_FRACTION * fnum(metrics["length_m"])
    ate = fnum(metrics["ate_rmse_m"])
    lost = read_csv(d / "run.csv")[0]["diverged"] == "1" or bool(metrics["error"]) or not ate <= limit
    return Score(limit if lost else ate, lost)


def table(rows: list[list[str]]) -> str:
    header, *body = [f"| {' | '.join(r)} |" for r in rows]
    return "\n".join([header, "|" + " --- |" * len(rows[0]), *body])


def ate_table(seqs: list[Sequence], scores: Scores) -> str:
    rows = [["Sequence", "OpenVINS (published)", *(v.label for v in VARIANTS)]]
    for s in seqs:
        cells = ["div" if x.diverged else f"{x.ate_m:.3f}" for x in (scores[s.name, v] for v in VARIANTS)]
        rows.append([s.name, f"{baselines.published(s.name)['OpenVINS'].ate_m:.2f}", *cells])
    return table(rows)


def init_table(seqs: list[Sequence], out: Path) -> str:
    columns = ["init", "init_gt_gap_s", "init_tilt_err_deg", "init_tilt_sigma_deg", "init_vel_err_mps",
               "init_vel_sigma_mps", "init_bg_err_rps", "init_ba_err_mps2"]  # fmt: skip
    rows = [["Sequence", *columns]]
    for s in seqs:
        r = read_csv(out / f"{s.name}_{VARIANTS[0].label}" / "run.csv")[0]
        rows.append([s.name, r["init"], *(f"{fnum(r[c]):.4f}" for c in columns[1:])])
    return table(rows)


def record_ratios(report: GateReport, seqs: list[Sequence], scores: Scores) -> None:
    for v in VARIANTS:
        of_variant = [(scores[s.name, v], baselines.published(s.name)["OpenVINS"].ate_m) for s in seqs]
        diverged = sum(x.diverged for x, _ in of_variant)
        ratio = float(np.exp(np.mean([np.log(x.ate_m / reference) for x, reference in of_variant])))
        report.record(f"{v.label}: diverged", diverged, "lower")
        report.record(f"{v.label}: ATE / OpenVINS (published), geometric mean", ratio, "lower")
        report.note(f"{v.label}: {ratio:.2f}x OpenVINS, {diverged} diverged of {len(seqs)}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--euroc", type=Path, default=large_data_dir() / "euroc")
    ap.add_argument("--noise", choices=NOISE, default="inflated", help="the filter's noise")
    ap.add_argument("--bias", choices=BIAS, default="gt", help="our initialization's prior biases")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out", help="gate_out subdirectory (default: stage3_init_study_<noise>_bias_<bias>)")
    args = ap.parse_args()

    out = gate_out(args.out or f"stage3_init_study_{args.noise}_bias_{args.bias}")
    report = GateReport(
        f"Stage 3 study: initialization, FEJ and ZUPT on EuRoC, {args.noise} filter noise, {args.bias} prior biases"
    )
    options = [*BIAS[args.bias], *NOISE[args.noise]]
    seqs = sequences.euroc(args.euroc)
    jobs = list(itertools.product(seqs, VARIANTS))
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for tracking in sequences.submit_tracking(ex, seqs):
            tracking.result()
        results = list(ex.map(lambda job: run_variant(job[0], job[1], options, out), jobs))
    scores = {(s.name, v): x for (s, v), x in zip(jobs, results)}
    report.check("runs finished", len(scores), ">=", len(jobs))
    record_ratios(report, seqs, scores)
    status = report.finish(out)
    tables = f"\n{ate_table(seqs, scores)}\n\n{init_table(seqs, out)}\n"
    with open(out / "report.md", "a") as f:
        f.write(tables)
    print(tables)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
