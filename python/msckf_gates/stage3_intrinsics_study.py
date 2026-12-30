"""Stage 3 study: is the published camera calibration of a rig off, and does that make our yaw drift?

OpenVINS refines focal length, image center and distortion while it runs and prints them. For each recording of a rig,
our stored runs are repeated with the change that OpenVINS made on the other recordings of that rig (median), never on
the same one: all of it, the center only, and with the opposite sign. The published camera is run again too, so that
msckf_run's defaults are the same for all. That recordings agree on a change proves little,
as they share their motion. A calibration to blame gets better with the change and worse with its opposite.

  python -m msckf_gates.stage3_intrinsics_study --ours DIR --setting LABEL --openvins DIR --rig uzh_indoor_45 ...

Writes gate_out/stage3_intrinsics_study/report.md.
"""

import argparse
import re
import shlex
from concurrent.futures import ThreadPoolExecutor
from dataclasses import astuple, dataclass
from pathlib import Path

import numpy as np
import yaml

from msckf_gates.common import gate_out, run, tool
from msckf_gates.comparison import UZH_SUFFIX, ate_of
from msckf_gates.conditions import stretches
from msckf_gates.stage3_full_comparison import our_names
from msckf_gates.stage3_noise_study import geometric_mean
from msckf_gates.stage3_repeat_study import VARIATIONS
from msckf_gates.stage3_systems_table import truth_of
from start_metrics import Poses, read_euroc_poses, read_tum

NUMBER = r"-?\d+\.\d+"
PRINTED = re.compile(
    rf"cam0 intrinsics = ({NUMBER}(?:,{NUMBER}){{3}}) \| ({NUMBER}(?:,{NUMBER}){{3}})\s*$", re.MULTILINE
)
SECONDS = 5.0
Camera = np.ndarray  # fx, fy, cx, cy and four distortion coefficients


PUBLISHED = "published"
Outcomes = dict[str, dict[str, "Outcome"]]  # by variant of the camera, then recording


@dataclass(frozen=True)
class Outcome:
    ate_m: float
    yaw_mean_deg: float  # signed, per stretch: a constant cause shows here


def variants(published: Camera, refined: Camera) -> dict[str, Camera]:
    center = published.copy()
    center[2:4] = refined[2:4]
    return {"all of the change": refined, "center only": center, "opposite change": 2.0 * published - refined}


def median_outcome(outcomes: list[Outcome]) -> Outcome:
    return Outcome(*map(float, np.median([astuple(o) for o in outcomes], axis=0)))


def refined_camera(log: Path) -> Camera | None:
    """The last complete one OpenVINS printed."""
    found = PRINTED.findall(log.read_text(errors="replace"))
    return np.array([float(x) for part in found[-1] for x in part.split(",")]) if found else None


def of_the_others(cameras: dict[str, Camera], name: str) -> Camera:
    others = [c for n, c in cameras.items() if n != name]
    if len(others) < 2:
        raise ValueError(f"too few other recordings of the rig of {name}")
    return np.median(others, axis=0)


def write_camchain(sensor_yaml: Path, camera: Camera, out: Path) -> None:
    """The EuRoC sensor.yaml's camera as a Kalibr camchain, with other intrinsics."""
    sensor = yaml.safe_load(sensor_yaml.read_text())
    T_imu_cam = np.array(sensor["T_BS"]["data"], dtype=float).reshape(4, 4)
    values = [float(x) for x in camera]
    cam0 = {
        "T_cam_imu": np.linalg.inv(T_imu_cam).tolist(),
        "camera_model": sensor["camera_model"],
        "distortion_model": sensor["distortion_model"],
        "intrinsics": values[:4],
        "distortion_coeffs": values[4:],
        "resolution": sensor["resolution"],
        "timeshift_cam_imu": sensor["timeshift_cam_imu"],
    }
    out.write_text(yaml.safe_dump({"cam0": cam0}))


def stored_command(run_dir: Path) -> list[str]:
    return shlex.split((run_dir.parent / f"{run_dir.name}.log").read_text().splitlines()[0])[1:]


def option(command: list[str], name: str) -> str:
    return command[len(command) - command[::-1].index(name)]


def outcome(run_dir: Path, truth: Poses) -> Outcome:
    yaw = [s.yaw_deg for s in stretches(read_tum(run_dir / "est.txt"), truth, SECONDS)]
    return Outcome(ate_of(run_dir / "eval" / "metrics.csv"), float(np.mean(yaw)))


def rerun(run_dir: Path, options: list[str], out: Path) -> Path:
    """The stored run with more options, which win over its own."""
    command = stored_command(run_dir)
    out.mkdir(parents=True, exist_ok=True)
    run([tool("msckf_run"), *command[1:], *options, "--out", out], log=out / "run.log")
    gt = option(command, "--gt")
    run([tool("msckf_eval"), "--gt", gt, "--gt-format", "euroc", "--est", out / "est.txt", "--name", out.name,
         "--out", out / "eval"], log=out / "eval.log")  # fmt: skip
    return out


def rerun_with_camera(run_dir: Path, camera: Camera, out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    camchain = out / "camchain.yaml"
    write_camchain(sensor_of(run_dir), camera, camchain)
    return rerun(run_dir, ["--camchain", str(camchain)], out)


def sensor_of(run_dir: Path) -> Path:
    return Path(option(stored_command(run_dir), "--euroc")) / "mav0" / "cam0" / "sensor.yaml"


def published_camera(sensor_yaml: Path) -> Camera:
    given = yaml.safe_load(sensor_yaml.read_text())
    return np.array(given["intrinsics"] + given["distortion_coefficients"], dtype=float)


def corrected_truth(runs: Path, setting: str, name: str) -> Poses:
    found = truth_of(runs, setting, name)
    gt = read_euroc_poses(found.gt)
    return Poses(gt.t - found.delay_s, gt.p, gt.R)


def rig_section(rig: str, change: np.ndarray, outcomes: Outcomes) -> str:
    lines = [
        f"## {rig}",
        "",
        f"OpenVINS's change of the camera on {len(change)} recordings, median (least to most):",
        "",
    ]
    for k, label in enumerate(("fx", "fy", "cx", "cy")):
        column = change[:, k]
        lines.append(f"- {label}: {np.median(column):+.2f} px ({column.min():+.2f} to {column.max():+.2f})")
    lines += ["", "Medians of 3 runs with varied IMU noise.", "",
              "| Camera | ATE, m | Over published | Better on | Mean yaw drift, deg per 5 s |",
              "| --- | ---: | ---: | ---: | ---: |"]  # fmt: skip
    published = outcomes[PUBLISHED]
    for label, runs in outcomes.items():
        ratios = [runs[n].ate_m / published[n].ate_m for n in runs]
        better = f"{sum(r < 1 for r in ratios)} of {len(ratios)}" if label != PUBLISHED else "-"
        yaw = float(np.mean([o.yaw_mean_deg for o in runs.values()]))
        ate = geometric_mean([o.ate_m for o in runs.values()])
        lines.append(f"| {label} | {ate:.3f} | {geometric_mean(ratios):.3f}x | {better} | {yaw:+.2f} |")
    names = [n.removesuffix(UZH_SUFFIX) for n in published]
    lines += ["", "| ATE, m | " + " | ".join(names) + " |", "| --- |" + " ---: |" * len(names)]
    lines += [f"| {v} | " + " | ".join(f"{o.ate_m:.3f}" for o in runs.values()) + " |" for v, runs in outcomes.items()]
    return "\n".join([*lines, ""])


def study_rig(rig: str, args: argparse.Namespace, out: Path) -> str:
    names = [n for n in our_names(args.ours, args.setting) if n.startswith(rig)]
    found = {n: refined_camera(args.openvins / n / "run.log") for n in names}
    cameras = {n: c for n, c in found.items() if c is not None}
    stored = {(n, v): args.ours / f"{n}_{args.setting}_{v:g}" for n in names for v in VARIATIONS}
    published = published_camera(sensor_of(stored[names[0], 1.0]))
    tried = {n: variants(published, of_the_others(cameras, n)) for n in names}
    outcomes: Outcomes = {}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        truths = dict(zip(names, ex.map(lambda n: corrected_truth(args.ours, args.setting, n), names)))
        dirs = {
            (PUBLISHED, n, v): ex.submit(rerun, d, [], out / f"{n}_{PUBLISHED}_{v:g}") for (n, v), d in stored.items()
        }
        for (n, v), d in stored.items():
            for label, camera in tried[n].items():
                target = out / f"{n}_{label.replace(' ', '_')}_{v:g}"
                dirs[label, n, v] = ex.submit(rerun_with_camera, d, camera, target)
        for label in (PUBLISHED, *tried[names[0]]):
            outcomes[label] = {
                n: median_outcome([outcome(dirs[label, n, v].result(), truths[n]) for v in VARIATIONS]) for n in names
            }
    return rig_section(rig, np.array(list(cameras.values())) - published, outcomes)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ours", type=Path, required=True, help="output folder of our study")
    ap.add_argument("--setting", required=True)
    ap.add_argument("--openvins", type=Path, required=True, help="its runs, with run.log")
    ap.add_argument("--rig", nargs="+", required=True, help="prefixes of recordings with one camera calibration")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    out = gate_out("stage3_intrinsics_study")
    text = "\n".join(study_rig(rig, args, out) for rig in args.rig)
    (out / "report.md").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
