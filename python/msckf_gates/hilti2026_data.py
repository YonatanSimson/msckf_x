"""Gate: Hilti 2026 data (scripts/data/fetch_hilti2026.sh, python/hilti2026_to_euroc.py).

Checks that the EuRoC export of each run is complete (image and IMU counts
equal the bag's metadata, timestamps strictly increasing), that its frames are
consistent (the mean world-frame specific force under gt_imu.csv is gravity),
and that COLMAP (python/hilti2026_colmap.py), with the converted calibration
held fixed, reconstructs the run against the LiDAR ground truth: registered
keyframes, mean reprojection error, and the cam0 ATE after a Sim(3) alignment
(tools/msckf_eval), leaving out the first SKIP_S seconds as the challenge does.

    python -m msckf_gates.hilti2026_data [--runs RUN_DIR...]
"""

import argparse
from pathlib import Path

import numpy as np
import yaml

import hilti2026_colmap as colmap
from euroc_layout import mean_world_specific_force
from hilti2026_to_euroc import CAMERA_TOPICS, IMU_TOPIC, dataset_root, sequence_name
from msckf_gates.common import GateReport, euroc_images, fnum, gate_out, large_data_dir, read_csv, run, tool

DEFAULT_RUNS = [large_data_dir() / "hilti2026" / "data" / "floor_1" / "2025-05-05" / "run_1"]
GRAVITY = np.array([0.0, 0.0, 9.81])
SKIP_S = 5.0


def bag_counts(run_dir: Path) -> dict[str, int]:
    """Message count per topic in the bag's metadata.yaml."""
    meta = yaml.safe_load((run_dir / "rosbag" / "metadata.yaml").read_text())["rosbag2_bagfile_information"]
    return {t["topic_metadata"]["name"]: int(t["message_count"]) for t in meta["topics_with_message_count"]}


def increasing(stamps: np.ndarray) -> bool:
    return bool(np.all(np.diff(stamps) > 0))


def check_export(report: GateReport, run_dir: Path) -> None:
    name, counts = sequence_name(run_dir), bag_counts(run_dir)
    for cam, topic in CAMERA_TOPICS.items():
        stamps = np.array([t for t, _ in euroc_images(run_dir / "mav0" / cam)])
        report.check(f"{name} {cam}: images missing from the export", counts[topic] - len(stamps), "<=", 0)
        report.check(f"{name} {cam}: timestamps increasing", float(increasing(stamps)), ">=", 1)
    imu = np.loadtxt(run_dir / "mav0" / "imu0" / "data.csv", delimiter=",", comments="#")
    report.check(f"{name}: IMU samples missing from the export", counts[IMU_TOPIC] - len(imu), "<=", 0)
    report.check(f"{name}: IMU timestamps increasing", float(increasing(imu[:, 0])), ">=", 1)
    gt = np.loadtxt(run_dir / "gt_imu.csv", delimiter=",", comments="#")
    force = mean_world_specific_force(imu, gt)
    report.check(f"{name}: mean world specific force minus gravity", float(np.linalg.norm(force - GRAVITY)),
                 "<=", 0.1, "m/s^2")  # fmt: skip


def colmap_ate(run_dir: Path, ws: Path, out: Path) -> float:
    """ATE RMSE (m) of COLMAP's cam0 trajectory after SKIP_S s, Sim(3)-aligned to the ground truth."""
    tum = np.loadtxt(ws / "cam0_tum.txt", comments="#", ndmin=2)
    start = euroc_images(run_dir / "mav0" / "cam0")[0][0] * 1e-9 + SKIP_S
    est = out / "colmap_cam0.txt"
    np.savetxt(est, tum[tum[:, 0] >= start], fmt="%.9f", header="timestamp tx ty tz qx qy qz qw")
    gt = dataset_root(run_dir) / "groundtruth" / f"{sequence_name(run_dir)}.txt"
    run([tool("msckf_eval"), "--gt", gt, "--gt-format", "tum", "--est", est, "--align", "sim3",
         "--name", sequence_name(run_dir), "--out", out / "eval"], out / "eval.log")  # fmt: skip
    return fnum(read_csv(out / "eval" / "metrics.csv")[0]["ate_rmse_m"])


def check_colmap(report: GateReport, run_dir: Path, out: Path) -> None:
    name, ws = sequence_name(run_dir), colmap.default_workspace(run_dir)
    colmap.prepare(run_dir, ws, colmap.DEFAULT_STRIDE)
    colmap.reconstruct(ws, dataset_root(run_dir) / "colmap" / colmap.VOCAB_TREE)
    colmap.export(ws)
    keyframes = len((ws / "image_list.txt").read_text().split())
    registered = colmap.registered_images(ws / "model_txt" / "images.txt")
    report.check(f"{name} COLMAP: keyframe images registered", registered / keyframes, ">=", 0.9)
    report.check(f"{name} COLMAP: mean reprojection error", colmap.mean_reprojection_error(ws), "<", 1.0, "px")
    report.check(f"{name} COLMAP: cam0 ATE RMSE (Sim3)", colmap_ate(run_dir, ws, out), "<", 0.05, "m")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", type=Path, default=DEFAULT_RUNS)
    args = ap.parse_args()
    report = GateReport("Hilti 2026 data: EuRoC export and COLMAP against the ground truth")
    for run_dir in args.runs:
        out = gate_out("hilti2026_data") / sequence_name(run_dir)
        out.mkdir(parents=True, exist_ok=True)
        check_export(report, run_dir)
        check_colmap(report, run_dir, out)
    return report.finish(gate_out("hilti2026_data"))


if __name__ == "__main__":
    raise SystemExit(main())
