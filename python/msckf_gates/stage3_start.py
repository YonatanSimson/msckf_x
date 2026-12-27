"""Stage 3 benchmark of the start alone: how good are the first 10 s?

A filter cannot revise a bad start, so the start is scored by itself. Two parts,
both without FEJ and scored by start_metrics from the poses alone:

  recording starts  each system's first 10 s from its own first pose, with the
                    time it took to get there: msckf_x runs here; OpenVINS,
                    OpenVIO and visloc are read from their benchmarks' output
  many starts       msckf_x started anew every --every seconds of each
                    recording, for enough starts to compare versions by

Errors are RMSE over the starts. Scale is measured only where the device moved.
Starts whose 10 s have no ground truth are left out of them; the tables count
the starts scored, and those that stopped early (diverged). The one check is
that the tool ran; the scores are recorded for benchmark_compare.

  python -m msckf_gates.stage3_start [--datasets euroc tumvi uzh] [--every 10] [-- msckf_run options]
"""

import argparse
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path

import numpy as np

from msckf_gates import sequences
from msckf_gates.common import GateReport, gate_out, read_csv, run, tool
from msckf_gates.comparison import System
from msckf_gates.sequences import Sequence
from msckf_gates.stage3_baselines import BAG_START_S
from msckf_gates.stage3_noise_study import dataset_sequences
from start_metrics import SPAN_S, Poses, StartScore, read_euroc_poses, read_tum, score_start, stopped_early

MAX_WAIT_S = 10.0  # for a start; later counts as no start
INIT_RESERVE_S = 6.0  # of recording the initialization needs after its last attempt
OURS = "msckf_x"
SCORES = [("ATE over 10 s", "ate_m", "m"), ("tilt", "tilt_deg", "deg"), ("velocity", "velocity_mps", "m/s"),
          ("scale error", "scale_error", "")]  # fmt: skip


@dataclass(frozen=True)
class Start:
    """One start: the seconds it took (NaN: none), its kind, its scores (None: not scored), and
    whether the trajectory stopped within the seconds to score."""

    wait_s: float
    kind: str = ""
    score: StartScore | None = None
    stopped: bool = False


@dataclass(frozen=True)
class Recording:
    seq: Sequence

    @cached_property
    def rows(self) -> list[str]:
        return sequences.tracks_csv(self.seq).read_text().splitlines()

    @cached_property
    def times_ns(self) -> np.ndarray:
        """Per row after the header."""
        return np.array([int(r.split(",", 2)[1]) for r in self.rows[1:]])

    @cached_property
    def truth(self) -> Poses:
        return read_euroc_poses(self.seq.gt)

    def write_excerpt(self, offset_s: float, path: Path) -> None:
        """The tracks a start at offset_s needs."""
        begin = self.times_ns[0] + round(offset_s * 1e9)
        end = begin + round((MAX_WAIT_S + SPAN_S + INIT_RESERVE_S) * 1e9)
        first, last = np.searchsorted(self.times_ns, [begin, end])
        rows = self.rows[1:]
        path.write_text("\n".join([self.rows[0], *rows[first:last]]) + "\n")

    def offsets(self, every_s: float) -> list[float]:
        """Starts whose first seconds have ground truth."""
        length = (self.times_ns[-1] - self.times_ns[0]) * 1e-9 - MAX_WAIT_S - SPAN_S
        begins = np.arange(0.0, max(length, every_s), every_s)
        t = self.times_ns[0] * 1e-9 + begins + MAX_WAIT_S / 2
        return [float(b) for b, at in zip(begins, t) if b == 0.0 or np.min(np.abs(self.truth.t - at)) < 1.0]


def run_start(job: tuple[Recording, float], args: argparse.Namespace) -> Start | None:
    """None (logged) if the tool failed for another reason than finding no start."""
    recording, offset_s = job
    seq = recording.seq
    d = gate_out(args.out) / "starts" / f"{seq.name}_{offset_s:g}s"
    d.mkdir(parents=True, exist_ok=True)
    recording.write_excerpt(offset_s, d / "tracks.csv")
    try:
        run([tool("msckf_run"), *seq.cam, "--tracks", d / "tracks.csv", "--imu-yaml", seq.imu_yaml, "--gt", seq.gt,
             "--bias", seq.bias, *seq.noise, "--no-fej", *args.options, "--out", d], log=d / "run.log")  # fmt: skip
    except RuntimeError as e:
        no_start = "initialization failed" in (d / "run.log").read_text()
        print(f"{d.name}: {'no start' if no_start else f'FAILED ({e})'}")
        return Start(math.nan) if no_start else None
    finally:
        (d / "tracks.csv").unlink()
    result = read_csv(d / "run.csv")[0]
    begin = recording.times_ns[0] * 1e-9 + offset_s
    if int(result["images"]) < 2:
        return Start(float(result["t_init"]) - begin, result["init"], stopped=True)
    start = start_from(read_tum(d / "est.txt"), begin, recording.truth)
    return replace(start, kind=result["init"]) if start.wait_s <= MAX_WAIT_S else Start(math.nan)


def start_from(est: Poses, begin_s: float, truth: Poses) -> Start:
    """The start of a trajectory of a system that got its first image at begin_s."""
    return Start(float(est.t[0]) - begin_s, "", score_start(est, truth), stopped_early(est))


def recorded_start(system: System, recording: Recording) -> Start | None:
    """The start of another system's run; None when it was not run."""
    est = system.run_dir(recording.seq) / system.trajectory
    if not est.exists():
        return None
    skipped_s = BAG_START_S.get(recording.seq.name, 0.0) if system.label == "OpenVINS" else 0.0
    try:
        return start_from(read_tum(est), recording.times_ns[0] * 1e-9 + skipped_s, recording.truth)
    except ValueError:
        return Start(math.nan)


def rmse(starts: list[Start], attribute: str) -> float:
    values = np.array([getattr(s.score, attribute) for s in starts if s.score])
    values = values[~np.isnan(values)]
    return float(np.sqrt(np.mean(values**2))) if len(values) else math.nan


def summary_row(label: str, starts: list[Start], measured: list[Start]) -> str:
    """Counts and wait of the starts, and the RMSEs of the measured ones."""
    waits = [s.wait_s for s in starts if not math.isnan(s.wait_s)]
    scored = sum(s.score is not None for s in starts)
    values = " | ".join(f"{rmse(measured, a):.3f}" for _, a, _ in SCORES)
    stopped = sum(s.stopped for s in starts)
    counts = f"{len(starts)} | {len(waits)} | {stopped} | {scored}"
    return f"| {label} | {counts} | {np.median(waits or [math.nan]):.1f} | {values} |"


SUMMARY_HEADER = ("| | starts tried | started | stopped early | scored | median wait, s | ATE over 10 s, m | tilt, deg "
                  "| velocity, m/s | scale error |\n| --- |" + " ---: |" * 9)  # fmt: skip


def dataset_of(seq: Sequence) -> str:
    return seq.name.split("_")[0]


def record_many(report: GateReport, starts: dict[str, list[Start]]) -> str:
    """Records the scores per dataset; the table, also by kind of start."""
    lines = [SUMMARY_HEADER]
    for dataset, all_starts in starts.items():
        lines.append(summary_row(f"**{dataset}**", all_starts, all_starts))
        for kind in sorted({s.kind for s in all_starts if s.kind}):
            of_kind = [s for s in all_starts if s.kind == kind]
            lines.append(summary_row(f"{dataset}, {kind}", of_kind, of_kind))
        for name, attribute, unit in SCORES:
            report.record(f"{dataset}, many starts: {name}, RMSE", rmse(all_starts, attribute), "lower", unit)
        started = sum(not math.isnan(s.wait_s) for s in all_starts) / len(all_starts)
        report.record(f"{dataset}, many starts: started within {MAX_WAIT_S:g} s", 100.0 * started, "higher", "%")
        report.record(f"{dataset}, many starts: stopped early", sum(s.stopped for s in all_starts), "lower")
    return "\n".join(lines) + "\n"


def compared_table(by_system: dict[str, dict[str, Start]]) -> str:
    """Per dataset, msckf_x against each other system, over the recordings that system was run on; the
    errors are over those both have a scored start on."""
    ours, lines = by_system[OURS], [SUMMARY_HEADER]
    datasets = dict.fromkeys(name.split("_")[0] for name in ours)
    for dataset, (label, theirs) in ((d, item) for d in datasets for item in by_system.items() if item[0] != OURS):
        tried = [n for n in theirs if n.startswith(f"{dataset}_") and n in ours]
        both = [n for n in tried if theirs[n].score and ours[n].score]
        if both:
            for name, starts in ((label, theirs), (f"{OURS}, same recordings", ours)):
                lines.append(summary_row(f"{dataset}: {name}", [starts[n] for n in tried], [starts[n] for n in both]))
    return "\n".join(lines) + "\n"


def recording_table(by_system: dict[str, dict[str, Start]]) -> str:
    """Wait and ATE over the first 10 s, per recording and system."""
    lines = ["| Recording | " + " | ".join(by_system) + " |", "| --- |" + " ---: |" * len(by_system)]
    for name in by_system[OURS]:
        cells = [s.get(name) for s in by_system.values()]
        text = ["-" if c is None or c.score is None else f"{c.score.ate_m:.3f} m at {c.wait_s:.1f} s" for c in cells]
        lines.append(f"| {name} | " + " | ".join(text) + " |")
    return "\n".join(lines) + "\n"


def other_systems() -> list[System]:
    return [
        System("OpenVINS", gate_out("stage3_baselines") / "openvins"),
        System("OpenVIO", gate_out("stage3_openvio")),
        System("visloc", gate_out("stage3_visloc"), trajectory="trajectory.tum"),
    ]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=["euroc", "tumvi", "uzh"])
    ap.add_argument("--every", type=float, default=10.0, help="s between the starts in a recording")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="stage3_start", help="gate_out subdirectory")
    ap.add_argument("options", nargs="*", help="msckf_run options, after --")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    out = gate_out(args.out)
    recordings = [Recording(s) for name in args.datasets for s in dataset_sequences(name)]
    with ThreadPoolExecutor(args.workers) as ex:
        for tracking in sequences.submit_tracking(ex, [r.seq for r in recordings]):
            tracking.result()
        jobs = [(r, offset) for r in recordings for offset in r.offsets(args.every)]
        done = list(ex.map(lambda job: run_start(job, args), jobs))
    report = GateReport("Stage 3: the start alone")
    report.check("starts that failed to run", done.count(None), "<=", 0)
    many: dict[str, list[Start]] = {}
    ours: dict[str, Start] = {}
    for (recording, offset), start in zip(jobs, done):
        if start is not None:
            many.setdefault(dataset_of(recording.seq), []).append(start)
            if offset == 0.0:
                ours[recording.seq.name] = start
    by_system = {OURS: ours}
    for system in other_systems():
        found = {r.seq.name: recorded_start(system, r) for r in recordings}
        by_system[system.label] = {name: s for name, s in found.items() if s is not None}
    text = f"\n## Many starts, {OURS}\n\n{record_many(report, many)}"
    text += f"\n## Recording starts\n\n{compared_table(by_system)}"
    text += "\nErrors over the recordings both systems have a scored start on.\n"
    text += f"\nATE over the first {SPAN_S:g} s and when they began.\n\n{recording_table(by_system)}"
    status = report.finish(out)
    with open(out / "report.md", "a") as f:
        f.write(text)
    print(text)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
