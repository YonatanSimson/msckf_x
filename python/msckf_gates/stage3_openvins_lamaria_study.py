"""Stage 3 study: how much of OpenVINS's LaMAria error comes from our settings?

OpenVINS ships no LaMAria config; stage3_baselines derives one from its EuRoC
config, with the datasheet IMU noise. Runs it again with the noise msckf_x uses
(x4, 2 px), with the camera intrinsics held fixed (the images are already
undistorted), and with both. Repeated, since OpenVINS varies from run to run.

  python -m msckf_gates.stage3_openvins_lamaria_study [--repeats 2]
"""

import argparse
import math
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from queue import Queue

from msckf_gates import sequences
from msckf_gates.common import REPO, GateReport, fnum, gate_out, large_data_dir, run
from msckf_gates.comparison import Reference, clear_run, evaluate
from msckf_gates.sequences import Sequence
from msckf_gates.stage3_baselines import ensure_bag, write_lamaria_config

NOISE_SCALE = 4.0
PIXELS = 2
FIRST_PORT = 11561  # of the ROS masters; the other benchmarks use lower ones


@dataclass(frozen=True)
class Variant:
    label: str
    noise_scale: float = 1.0
    estimator: tuple[tuple[str, str], ...] = ()


PIXEL_NOISE = (("up_msckf_sigma_px", str(PIXELS)), ("up_slam_sigma_px", str(PIXELS)))
FIXED = (("calib_cam_intrinsics", "false"),)
VARIANTS = [
    Variant("as_benchmarked"),
    Variant("our_noise", NOISE_SCALE, PIXEL_NOISE),
    Variant("fixed_intrinsics", 1.0, FIXED),
    Variant("both", NOISE_SCALE, (*PIXEL_NOISE, *FIXED)),
]


def write_variant(seq: Sequence, variant: Variant, out: Path) -> Path:
    """The benchmark's config for the sequence, changed as the variant says."""
    d = out / "config" / f"{seq.name}_{variant.label}"
    shutil.copytree(write_lamaria_config("openvins", seq, out / "base"), d, dirs_exist_ok=True)
    estimator = (d / "estimator_config.yaml").read_text()
    for key, value in variant.estimator:
        estimator, found = re.subn(rf"^{key}: \S+", f"{key}: {value}", estimator, flags=re.M)
        if found != 1:
            raise RuntimeError(f"{key} is not in OpenVINS's config")
    (d / "estimator_config.yaml").write_text(estimator)
    imu = d / "kalibr_imu_chain.yaml"
    scaled = re.sub(
        r"^(\s*\w+_(?:noise_density|random_walk): )(\S+)",
        lambda m: f"{m[1]}{float(m[2]) * variant.noise_scale}",
        imu.read_text(),
        flags=re.M,
    )
    imu.write_text(scaled)
    return d


def run_variant(job: tuple[Sequence, Variant, int], ports: "Queue[int]", out: Path) -> float:
    """The run's ATE in m; NaN (logged) if it failed."""
    seq, variant, repeat = job
    d = out / f"{seq.name}_{variant.label}_{repeat}"
    d.mkdir(parents=True, exist_ok=True)
    clear_run(d, ["est.txt"])
    port = ports.get()
    try:
        run([REPO / "scripts" / "baselines" / "run_baseline.sh", "openvins", out / "config" /
             f"{seq.name}_{variant.label}", ensure_bag(seq), d],
            env={"ROS_MASTER_URI": f"http://localhost:{port}"})  # fmt: skip
        return fnum(evaluate(d / "est.txt", Reference(seq.gt, "euroc", "posyaw"), d / "eval")["ate_rmse_m"])
    except RuntimeError as e:
        print(f"{d.name}: FAILED ({e})")
        return math.nan
    finally:
        ports.put(port)


def table(seqs: list[Sequence], ates: dict[tuple[str, str], list[float]]) -> str:
    lines = ["| Sequence | " + " | ".join(v.label for v in VARIANTS) + " |", "| --- |" + " --- |" * len(VARIANTS)]
    for seq in seqs:
        cells = [" / ".join(f"{a:.3f}" for a in ates[seq.name, v.label]) for v in VARIANTS]
        lines.append(f"| {seq.name} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--workers", type=int, default=3, help="OpenVINS uses several threads each")
    ap.add_argument("--out", default="stage3_openvins_lamaria_study", help="gate_out subdirectory")
    args = ap.parse_args()
    out = gate_out(args.out)
    seqs = sequences.converted("lamaria", [large_data_dir() / "lamaria" / "training" / n for n in sequences.LAMARIA])
    for seq in seqs:
        for variant in VARIANTS:
            write_variant(seq, variant, out)
    ports: "Queue[int]" = Queue()
    for port in range(FIRST_PORT, FIRST_PORT + args.workers):
        ports.put(port)
    jobs = [(s, v, r) for r in range(args.repeats) for s in seqs for v in VARIANTS]
    with ThreadPoolExecutor(args.workers) as ex:
        done = list(ex.map(lambda job: run_variant(job, ports, out), jobs))
    ates: dict[tuple[str, str], list[float]] = {}
    for (seq, variant, _), ate in zip(jobs, done):
        ates.setdefault((seq.name, variant.label), []).append(ate)
    report = GateReport("Stage 3 study: OpenVINS's settings on LaMAria")
    report.check("runs failed", sum(math.isnan(a) for a in done), "<=", 0)
    status = report.finish(out)
    text = f"\nATE in m after position and yaw alignment, per repeat.\n\n{table(seqs, ates)}"
    with open(out / "report.md", "a") as f:
        f.write(text)
    print(text)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
