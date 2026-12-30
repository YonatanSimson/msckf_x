"""Stage 3 study: the filter's settings judged on the median of several runs.

One run per sequence cannot tell a small gain from chance: EuRoC MH_04 moves by
a factor of three between two runs of OpenVINS. Every setting therefore runs
with the filter's IMU noise as it is, x0.9 and x1.1 (OpenVIO's paper varies its
runs the same way), the initialization unchanged.

Per setting and dataset: runs lost, the geometric mean of the median ATE over
that of the first setting and over the OpenVINS ATE measured here
(stage3_baselines, where it kept track), the spread (largest over smallest ATE of a sequence) and
the back end's time per image. A median that is itself a lost run counts with
the ATE at which a run is called lost.

  python -m msckf_gates.stage3_repeat_study [--datasets euroc tumvi uzh] [--sequences V1_03 V2_03]
      [--setting LABEL="msckf_run options" ...]

{sequence} in the options stands for the sequence's name.
"""

import argparse
import itertools
import math
import shlex
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from msckf_gates import sequences
from msckf_gates.common import FEJ_ONLY, GateReport, fnum, gate_out, read_csv
from msckf_gates.comparison import ate_of, cell
from msckf_gates.sequences import Sequence
from msckf_gates.stage3_noise_study import Result, Setting, dataset_sequences, geometric_mean, run_setting

VARIATIONS: tuple[float, ...] = (1.0, 0.9, 1.1)  # of the filter's IMU noise
FILTER_SCALE, INIT_SCALE = "--filter-imu-noise-scale", "--imu-noise-scale"
NO_FEJ = Setting("no_fej", ("--no-fej",))
FEJ = Setting("fej", FEJ_ONLY)


@dataclass(frozen=True)
class Repeats:
    """The runs of one sequence with one setting."""

    ates_m: tuple[float, ...]  # a lost run counts at the ATE that calls it lost
    lost: int
    time_ms: float  # per image, median of the runs' means

    @property
    def median_m(self) -> float:
        return float(np.median(self.ates_m))

    @property
    def spread(self) -> float:
        return max(self.ates_m) / min(self.ates_m)


Table = dict[str, dict[str, Repeats]]  # setting label -> sequence name


def varied(seq: Sequence, setting: Setting, variation: float) -> Setting:
    """The setting with the filter's IMU noise, its own or else the sequence's, scaled by the variation."""
    source, key = (setting.options, FILTER_SCALE) if FILTER_SCALE in setting.options else (seq.noise, INIT_SCALE)
    scale = variation * float(source[source.index(key) + 1])
    own = [option.replace("{sequence}", seq.name) for option in setting.options]
    return Setting(f"{setting.label}_{variation:g}", (*own, FILTER_SCALE, f"{scale:g}"))


def mean_time_ms(run_dir: Path) -> float:
    return float(np.mean([fnum(f["time_ms"]) for f in read_csv(run_dir / "frames.csv")]))


def repeats_of(runs: list[Result], dirs: list[Path]) -> Repeats:
    time_ms = float(np.median([mean_time_ms(d) for d in dirs]))
    return Repeats(tuple(r.ate_m for r in runs), sum(r.diverged for r in runs), time_ms)


def run_table(seqs: list[Sequence], settings: list[Setting], workers: int, out: Path) -> tuple[Table, int]:
    """The repeats of every sequence whose runs all finished, and the number of failed runs."""
    jobs = list(itertools.product(settings, seqs, VARIATIONS))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for tracking in sequences.submit_tracking(ex, seqs):
            tracking.result()
        results = list(ex.map(lambda j: run_setting(j[1], varied(j[1], j[0], j[2]), [], out), jobs))
    by_job = {(s.label, seq.name, v): r for (s, seq, v), r in zip(jobs, results)}
    table: Table = {s.label: {} for s in settings}
    for setting, seq in itertools.product(settings, seqs):
        runs = [r for v in VARIATIONS if (r := by_job[setting.label, seq.name, v]) is not None]
        if len(runs) == len(VARIATIONS):
            dirs = [out / f"{seq.name}_{varied(seq, setting, v).label}" for v in VARIATIONS]
            table[setting.label][seq.name] = repeats_of(runs, dirs)
    return table, sum(r is None for r in results)


def openvins_ate(name: str) -> float:
    """The ATE measured by stage3_baselines: NaN when not run, infinite when OpenVINS lost track."""
    return ate_of(gate_out("stage3_baselines") / "openvins" / name / "eval" / "metrics.csv")


def record_setting(report: GateReport, label: str, runs: dict[str, Repeats], first: dict[str, Repeats]) -> None:
    common = [n for n in runs if n in first]
    if not common:
        return
    ratio = geometric_mean([runs[n].median_m / first[n].median_m for n in common])
    versus = [runs[n].median_m / ate for n in common if math.isfinite(ate := openvins_ate(n))]
    lost = sum(runs[n].lost for n in common)
    spread = [runs[n].spread for n in common]
    time_ms = float(np.mean([runs[n].time_ms for n in common]))
    report.record(f"{label}: median ATE / first setting, geometric mean", ratio, "lower")
    report.record(f"{label}: runs lost", lost, "lower")
    report.record(f"{label}: back end time per image", time_ms, "lower", "ms")
    openvins = f", {geometric_mean(versus):.3f}x OpenVINS on {len(versus)}" if versus else ""
    report.note(f"{label}: {ratio:.3f}x the first setting{openvins}, {lost} of {len(VARIATIONS) * len(common)} runs "
                f"lost, spread median {np.median(spread):.2f}x worst {max(spread):.2f}x, {time_ms:.1f} ms")  # fmt: skip


def ate_table(table: Table) -> str:
    """Median ATE in m with the smallest and largest of the runs."""
    names = list(dict.fromkeys(n for runs in table.values() for n in runs))
    lines = ["| Sequence | OpenVINS | " + " | ".join(table) + " |", "| --- |" + " ---: |" * (len(table) + 1)]
    for name in names:
        cells = [cell(openvins_ate(name))]
        for runs in table.values():
            r = runs.get(name)
            cells.append(f"{r.median_m:.3f} ({min(r.ates_m):.3f}-{max(r.ates_m):.3f})" if r else "failed")
        lines.append(f"| {name.removesuffix('_snapdragon_with_gt')} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def parse_setting(text: str) -> Setting:
    label, separator, options = text.partition("=")
    if not label or not separator:
        raise argparse.ArgumentTypeError(f'"{text}" is not LABEL="msckf_run options"')
    return Setting(label, tuple(shlex.split(options)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=["euroc", "tumvi", "uzh"])
    ap.add_argument("--sequences", nargs="+", default=[""], help="parts of the names to run, default all")
    ap.add_argument("--setting", type=parse_setting, action="append", help='LABEL="msckf_run options", repeatable')
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out", default="stage3_repeat_study", help="gate_out subdirectory")
    args = ap.parse_args()
    out = gate_out(args.out)
    by_dataset = {d: sequences.matching(dataset_sequences(d), args.sequences) for d in args.datasets}
    settings = args.setting or [NO_FEJ, FEJ]
    if len({s.label for s in settings}) < len(settings):
        ap.error("two settings with the same label")
    table, failed = run_table(
        list({s.name: s for seqs in by_dataset.values() for s in seqs}.values()), settings, args.workers, out
    )
    report = GateReport("Stage 3 study: medians of varied runs")
    report.check("runs failed", failed, "<=", 0)
    for dataset, seqs in by_dataset.items():
        parts = {label: {s.name: runs[s.name] for s in seqs if s.name in runs} for label, runs in table.items()}
        for label, runs in parts.items():
            record_setting(report, f"{dataset}, {label}", runs, parts[settings[0].label])
    status = report.finish(out)
    with open(out / "report.md", "a") as f:
        f.write(f"\n{ate_table(table)}")
    print(ate_table(table))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
