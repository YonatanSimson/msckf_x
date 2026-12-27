"""Stage 3 benchmark: every system started at the same random moments.

Draws --count moments per dataset (EuRoC, TUM-VI) where the device rests and as
many where it moves, by the ground truth, cuts a clip from each and starts
msckf_x, OpenVINS, OpenVIO and visloc on it, monocular and unmodified, with the
settings of their own benchmarks. "OpenVINS dynamic" is OpenVINS with its
moving start on, which its configs leave off. msckf_x uses the recording's
tracks, cut at the same moment.

A good start begins within MAX_WAIT_S and stays within GOOD_ATE_M over its first
10 s (start_metrics). Errors are RMSE over the starts that are not lost
(LOST_ATE_M). EuRoC: msckf_x gets ground-truth biases as its prior and visloc
its fixed calibration biases, as in their benchmarks.

  python -m msckf_gates.stage3_start_compare [--count 20] [--seed 1] [--systems ...]
"""

import argparse
import math
import shutil
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from queue import Queue

import numpy as np

from euroc_to_rosbag import write_bag
from msckf_gates.common import REPO, GateReport, gate_out, run
from msckf_gates.comparison import clear_run
from msckf_gates.openvio_data import options
from msckf_gates.openvio_runs import config_of as openvio_config
from msckf_gates.openvio_runs import openvio_dir, openvio_tool
from msckf_gates.sequences import Sequence
from msckf_gates.stage3_baselines import config_of as openvins_config
from msckf_gates.stage3_baselines import euroc_dir, non_commercial
from msckf_gates.stage3_noise_study import dataset_sequences
from msckf_gates.stage3_start import INIT_RESERVE_S, MAX_WAIT_S, Recording, Start, rmse, run_start, start_from
from msckf_gates.stage3_visloc import run_visloc
from start_clips import choose, cut_clip, moments
from start_metrics import SPAN_S, read_tum

CLIP_S = MAX_WAIT_S + SPAN_S + INIT_RESERVE_S
GOOD_ATE_M = 0.1
LOST_ATE_M = 1.0
SYSTEMS = ["OpenVINS", "OpenVINS dynamic", "OpenVIO", "visloc"]
PORTS = range(11511, 11531)  # of ROS masters; stage3_baselines uses others


@dataclass(frozen=True)
class Clip:
    recording: Recording
    motion: str  # still, moving
    offset_s: float  # from the recording's first image
    root: Path

    @property
    def dataset(self) -> str:
        return self.recording.seq.name.split("_")[0]

    @property
    def name(self) -> str:
        return f"{self.recording.seq.name}_{self.offset_s:g}s"

    @property
    def folder(self) -> Path:
        return self.root / "clips" / self.name

    @property
    def begin_s(self) -> float:
        return self.recording.times_ns[0] * 1e-9 + self.offset_s

    def sequence(self) -> Sequence:
        """The clip as a recording of its own."""
        cam = [self.folder if c == euroc_dir(self.recording.seq) else c for c in self.recording.seq.cam]
        return replace(self.recording.seq, name=self.name, cam=cam)

    def cut(self) -> None:
        begin = self.recording.times_ns[0] + round(self.offset_s * 1e9)
        cut_clip(euroc_dir(self.recording.seq), self.folder, (int(begin), int(begin + round(CLIP_S * 1e9))))
        script = openvio_dir() / "scripts" / "python" / "prepare_asl_dataset.py"
        run([sys.executable, script, self.folder], log=self.folder / "prepare.log")
        topics, imu_topic = openvins_config(self.recording.seq)[1]
        write_bag(self.folder, self.folder / "clip.bag", ["cam0"], topics, imu_topic)


class OpenVins:
    """OpenVINS with its own config, or with its moving start turned on."""

    def __init__(self, root: Path, dynamic: bool) -> None:
        self.root, self.dynamic = root, dynamic
        self.ports: Queue[int] = Queue()
        for port in PORTS[::2] if dynamic else PORTS[1::2]:
            self.ports.put(port)

    def config(self, clip: Clip) -> str:
        name = openvins_config(clip.recording.seq)[0]
        return str(self.root / "config" / name) if self.dynamic else name

    def write_configs(self) -> None:
        for name in ("euroc_mav", "tum_vi"):
            folder = self.root / "config" / name
            shutil.copytree(non_commercial() / "open_vins" / "config" / name, folder, dirs_exist_ok=True)
            text = (folder / "estimator_config.yaml").read_text()
            if "init_dyn_use: false" not in text:
                raise RuntimeError(f"{name}: init_dyn_use is not where it was")
            (folder / "estimator_config.yaml").write_text(text.replace("init_dyn_use: false", "init_dyn_use: true"))

    def __call__(self, clip: Clip) -> Path:
        d, port = self.root / clip.name, self.ports.get()
        clear_run(d, ["est.txt"])
        try:
            run([REPO / "scripts" / "baselines" / "run_baseline.sh", "openvins", self.config(clip),
                 clip.folder / "clip.bag", d], env={"ROS_MASTER_URI": f"http://localhost:{port}"})  # fmt: skip
        finally:
            self.ports.put(port)
        return d / "est.txt"


def openvio(clip: Clip) -> Path:
    config, settings = openvio_config(clip.recording.seq)
    d = clip.root / "openvio" / clip.name
    d.mkdir(parents=True, exist_ok=True)
    clear_run(d, ["est.txt"])
    run([openvio_tool(), "odometry", "--dataset_path", clip.folder / "mav0", "--config_path", config,
         "--output_path", d / "est.txt", *options(settings)], log=d / "run.log")  # fmt: skip
    return d / "est.txt"


def visloc(clip: Clip) -> Path:
    run_visloc(clip.sequence(), clip.root / "visloc", 1)
    return clip.root / "visloc" / clip.name / "trajectory.tum"


Runner = Callable[[Clip], Path]


def start_of(runner: Runner, clip: Clip) -> Start:
    """The runner's start on the clip; without a trajectory within the wait, no start."""
    try:
        poses = read_tum(runner(clip))
    except (RuntimeError, OSError, ValueError, IndexError) as e:
        print(f"{clip.name}: no trajectory ({str(e)[:200]})")
        return Start(math.nan)
    start = start_from(poses, clip.begin_s, clip.recording.truth)
    return start if start.wait_s <= MAX_WAIT_S else Start(math.nan)


def ours(clip: Clip, args: argparse.Namespace) -> Start:
    start = run_start((clip.recording, clip.offset_s), args)
    if start is None:
        raise RuntimeError(f"msckf_run failed on {clip.name}")
    return start


def draw_clips(args: argparse.Namespace) -> list[Clip]:
    clips = []
    for dataset in args.datasets:
        recordings = {s.name: Recording(s) for s in dataset_sequences(dataset)}
        found: dict[str, list[tuple[str, float]]] = {"still": [], "moving": []}
        for name, r in recordings.items():
            first, last = r.times_ns[0] * 1e-9, r.times_ns[-1] * 1e-9
            for motion, times in moments(r.truth, first, last - CLIP_S).items():
                found[motion] += [(name, round(t - first, 3)) for t in times if ends_with_truth(r, t)]
        for motion, candidates in found.items():
            print(f"{dataset}, {motion}: {len(candidates)} moments")
            clips += [
                Clip(recordings[n], motion, t, gate_out(args.out)) for n, t in choose(candidates, args.count, args.seed)
            ]
    return clips


def ends_with_truth(recording: Recording, t: float) -> bool:
    """Whether the ground truth goes on through the latest start's first seconds."""
    inside = recording.truth.between(t, t + MAX_WAIT_S + SPAN_S).t
    return (
        len(inside) > 1 and inside[-1] - inside[0] > MAX_WAIT_S + SPAN_S - 1.0 and float(np.max(np.diff(inside))) < 0.5
    )


HEADER = ("| Starts | system | good | started | lost | median wait, s | ATE over 10 s, m | tilt, deg | velocity, m/s "
          "| scale error |\n| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")  # fmt: skip


def summary(starts: list[Start]) -> list[float]:
    """Good, started, lost (counts), the median wait, and the RMSEs of the starts not lost."""
    waits = [s.wait_s for s in starts if not math.isnan(s.wait_s)]
    kept = [s for s in starts if s.score and s.score.ate_m <= LOST_ATE_M]
    good = sum(s.score is not None and s.score.ate_m <= GOOD_ATE_M for s in starts)
    errors = [rmse(kept, a) for a in ("ate_m", "tilt_deg", "velocity_mps", "scale_error")]
    return [good, len(waits), len(waits) - len(kept), float(np.median(waits)) if waits else math.nan, *errors]


def record_group(report: GateReport, group: str, results: dict[str, list[Start]]) -> list[str]:
    lines = []
    for system, starts in results.items():
        good, started, lost, wait, *errors = summary(starts)
        n = len(starts)
        cells = [f"{good:g} of {n}", f"{started:g}", f"{lost:g}", f"{wait:.1f}", *(f"{e:.3f}" for e in errors)]
        lines.append(f"| {group} | {system} | {' | '.join(cells)} |")
        if system == "msckf_x":
            report.record(f"{group}: good starts", 100.0 * good / n, "higher", "%")
            report.record(f"{group}: ATE over 10 s, RMSE of the starts not lost", errors[0], "lower", "m")
    return lines


def clip_table(clips: list[Clip], results: dict[str, list[Start]]) -> str:
    lines = ["| Clip | motion | " + " | ".join(results) + " |", "| --- | --- |" + " ---: |" * len(results)]
    for i, clip in enumerate(clips):
        starts = [r[i] for r in results.values()]
        cells = [f"{s.score.ate_m:.3f} m at {s.wait_s:.1f} s" if s.score else "no start" if math.isnan(s.wait_s)
                 else "stopped early" for s in starts]  # fmt: skip
        lines.append(f"| {clip.name} | {clip.motion} | {' | '.join(cells)} |")
    return "\n".join(lines) + "\n"


def other_runners(names: list[str], out: Path) -> dict[str, Runner]:
    dynamic = OpenVins(out / "openvins_dynamic", True)
    dynamic.write_configs()
    known: dict[str, Runner] = {"OpenVINS": OpenVins(out / "openvins", False), "OpenVINS dynamic": dynamic,
                                "OpenVIO": openvio, "visloc": visloc}  # fmt: skip
    return {name: known[name] for name in names}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=["euroc", "tumvi"], choices=["euroc", "tumvi"])
    ap.add_argument("--count", type=int, default=20, help="clips per dataset and kind of motion")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--systems", nargs="+", default=SYSTEMS, choices=SYSTEMS, help="besides msckf_x")
    ap.add_argument(
        "--workers",
        type=int,
        default=4,
        help="OpenVINS uses several threads, and its moving start "
        "has a time limit that an overloaded machine distorts",
    )
    ap.add_argument("--out", default="stage3_start_compare", help="gate_out subdirectory")
    ap.add_argument("options", nargs="*", help="msckf_run options, after --")
    return ap.parse_args()


def run_systems(clips: list[Clip], args: argparse.Namespace) -> dict[str, list[Start]]:
    """Every system's starts, in the order of the clips."""
    runners = other_runners(args.systems, gate_out(args.out))
    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(Clip.cut, clips))
        results = {"msckf_x": list(ex.map(lambda c: ours(c, args), clips))}
        for system, runner in runners.items():
            results[system] = list(ex.map(lambda c, r=runner: start_of(r, c), clips))
    for clip in clips:
        (clip.folder / "clip.bag").unlink()
    return results


def main() -> int:
    args = parse_args()
    out = gate_out(args.out)
    clips = draw_clips(args)
    results = run_systems(clips, args)
    report = GateReport("Stage 3: every system started at the same moments")
    report.check("clips", len(clips), ">=", 1)
    lines = [HEADER]
    for group in dict.fromkeys((c.dataset, c.motion) for c in clips):
        members = [i for i, c in enumerate(clips) if (c.dataset, c.motion) == group]
        lines += record_group(report, ", ".join(group), {s: [r[i] for i in members] for s, r in results.items()})
    text = "\n" + "\n".join(lines) + f"\n\n{clip_table(clips, results)}"
    status = report.finish(out)
    with open(out / "report.md", "a") as f:
        f.write(text)
    print(text)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
