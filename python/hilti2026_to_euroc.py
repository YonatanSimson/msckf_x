#!/usr/bin/env python3
"""Adds the EuRoC layout our tools read to Hilti-Trimble SLAM Challenge 2026
runs (scripts/data/fetch_hilti2026.sh), next to their ROS 2 bag:

  <run>/mav0/cam0/data.csv, data/<t_ns>.jpg  front fisheye, 1472x1440, 30 Hz, the
                                             bag's JPEG bytes (not re-encoded)
  <run>/mav0/cam1/...                        back fisheye
  <run>/mav0/camN/sensor.yaml                pinhole-equidistant (Kannala-Brandt)
                                             intrinsics, T_BS and timeshift_cam_imu
                                             from calibration/kalibr_imucam_chain.yaml
  <run>/mav0/imu0/data.csv, sensor.yaml      /imu/data_raw (1 kHz), Kalibr noise
  <run>/gt_imu.csv                           groundtruth/<seq>.txt (pose of cam0 in
                                             the map, TUM, stamped on the camera
                                             clock) as the pose of the IMU on the
                                             IMU clock: T_map_imu = T_map_cam0
                                             T_cam0_imu at t + timeshift_cam_imu

Timestamps are the message header stamps (the dataset adds 1e4 s to all of
them). Prints the mean world-frame specific force under the ground truth,
(0, 0, +g) when the frames are right.

    python python/hilti2026_to_euroc.py [RUN_DIR...]

RUN_DIR (data/floor_X/DATE/run_Z) defaults to every run under
<MSCKF_DATA_LARGE>/hilti2026 with a bag.
"""

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore

from euroc_layout import (
    gravity_check_line,
    rigid,
    write_camera_sensor_yaml,
    write_ground_truth,
    write_imu_csv,
    write_imu_sensor_yaml,
)
from msckf_gates.common import large_data_dir, quat_wxyz

CAMERA_TOPICS: dict[str, str] = {"cam0": "/cam0/image_raw/compressed", "cam1": "/cam1/image_raw/compressed"}
IMU_TOPIC = "/imu/data_raw"
CAMERA_HZ = 30.0
JPEG_MAGIC = b"\xff\xd8"


def dataset_root(run_dir: Path) -> Path:
    """The fetch destination holding calibration/ and groundtruth/: run_dir is <root>/data/floor_X/DATE/run_Z."""
    return run_dir.parents[3]


def sequence_name(run_dir: Path) -> str:
    """data/floor_1/2025-05-05/run_1 -> floor_1_2025-05-05_run_1, the ground truth's file name."""
    return f"{run_dir.parents[1].name}_{run_dir.parent.name}_{run_dir.name}"


def load_kalibr(path: Path) -> dict:
    """A Kalibr YAML; the OpenCV '%YAML:1.0' header line is not YAML 1.1 and is skipped."""
    text = path.read_text()
    return yaml.safe_load(text.split("\n", 1)[1] if text.startswith("%YAML") else text)


def write_cameras(run_dir: Path, chain: dict) -> None:
    for cam in CAMERA_TOPICS:
        c = chain[cam]
        out = run_dir / "mav0" / cam
        (out / "data").mkdir(parents=True, exist_ok=True)
        T_BS = np.linalg.inv(np.array(c["T_cam_imu"], dtype=np.float64))
        model = {
            "camera_model": c["camera_model"],
            "intrinsics": c["intrinsics"],
            "distortion_model": c["distortion_model"],
            "distortion_coefficients": c["distortion_coeffs"],
            "timeshift_cam_imu": c["timeshift_cam_imu"],
        }
        comment = f"Hilti 2026 {sequence_name(run_dir)} {cam}, by python/hilti2026_to_euroc.py"
        write_camera_sensor_yaml(out / "sensor.yaml", T_BS, c["resolution"], CAMERA_HZ, model, comment)


def write_image(cam_dir: Path, t_ns: int, jpeg: bytes) -> str:
    """Writes the JPEG as data/<t_ns>.jpg (kept if already complete); returns the file name."""
    if jpeg[:2] != JPEG_MAGIC:
        raise ValueError(f"{cam_dir.name} image at {t_ns} ns is not a JPEG")
    name = f"{t_ns}.jpg"
    path = cam_dir / "data" / name
    if not path.exists() or path.stat().st_size != len(jpeg):
        path.write_bytes(jpeg)
    return name


def stamp_ns(msg) -> int:
    return int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)


def imu_row(msg) -> list[float]:
    w, a = msg.angular_velocity, msg.linear_acceleration
    return [stamp_ns(msg), w.x, w.y, w.z, a.x, a.y, a.z]


def export_bag(run_dir: Path) -> tuple[dict[str, list[tuple[int, str]]], np.ndarray]:
    """Writes every image; returns the (t_ns, file) rows per camera and the IMU rows 't_ns w a'."""
    topic_cam = {topic: cam for cam, topic in CAMERA_TOPICS.items()}
    images: dict[str, list[tuple[int, str]]] = {cam: [] for cam in CAMERA_TOPICS}
    imu: list[list[float]] = []
    with AnyReader([run_dir / "rosbag"], default_typestore=get_typestore(Stores.ROS2_JAZZY)) as reader:
        for conn, _, raw in reader.messages(connections=reader.connections):
            msg: Any = reader.deserialize(raw, conn.msgtype)
            if conn.topic == IMU_TOPIC:
                imu.append(imu_row(msg))
            elif conn.topic in topic_cam:
                cam = topic_cam[conn.topic]
                t = stamp_ns(msg)
                images[cam].append((t, write_image(run_dir / "mav0" / cam, t, bytes(msg.data))))
    return images, np.array(sorted(imu), dtype=np.float64)


def write_image_lists(run_dir: Path, images: dict[str, list[tuple[int, str]]]) -> None:
    for cam, rows in images.items():
        with open(run_dir / "mav0" / cam / "data.csv", "w") as f:
            f.write("#timestamp [ns],filename\n")
            f.writelines(f"{t},{name}\n" for t, name in sorted(rows))


def imu_poses(cam0_tum: np.ndarray, T_cam0_imu: np.ndarray, timeshift_cam_imu: float) -> np.ndarray:
    """Rows 't tx ty tz qx qy qz qw' of T_map_cam0 (camera clock, s) -> rows 't_ns p q_wxyz' of T_map_imu
    on the IMU clock (Kalibr: t_imu = t_cam + timeshift_cam_imu)."""
    gt = np.empty((len(cam0_tum), 8))
    for k, r in enumerate(cam0_tum):
        T = rigid(r[4:8], r[1:4]) @ T_cam0_imu
        gt[k] = [round((r[0] + timeshift_cam_imu) * 1e9), *T[:3, 3], *quat_wxyz(T[:3, :3])]
    return gt


def write_imu_ground_truth(run_dir: Path, cam0: dict) -> np.ndarray:
    """gt_imu.csv from groundtruth/<seq>.txt (cam0 in the map, camera clock); returns its rows."""
    cam0_tum = np.loadtxt(dataset_root(run_dir) / "groundtruth" / f"{sequence_name(run_dir)}.txt", comments="#")
    T_cam0_imu = np.array(cam0["T_cam_imu"], dtype=np.float64)
    gt = imu_poses(cam0_tum, T_cam0_imu, float(cam0["timeshift_cam_imu"]))
    write_ground_truth(gt, run_dir / "gt_imu.csv")
    return gt


def convert(run_dir: Path) -> None:
    root = dataset_root(run_dir)
    chain = load_kalibr(root / "calibration" / "kalibr_imucam_chain.yaml")
    imu_noise = load_kalibr(root / "calibration" / "kalibr_imu_chain.yaml")["imu0"]
    write_cameras(run_dir, chain)
    images, imu = export_bag(run_dir)
    write_image_lists(run_dir, images)
    (run_dir / "mav0" / "imu0").mkdir(parents=True, exist_ok=True)
    write_imu_csv(imu, run_dir / "mav0" / "imu0" / "data.csv")
    write_imu_sensor_yaml(run_dir / "mav0" / "imu0" / "sensor.yaml", float(imu_noise["update_rate"]), imu_noise,
                          "Insta360 One RS IMU, noise from calibration/kalibr_imu_chain.yaml")  # fmt: skip
    gt = write_imu_ground_truth(run_dir, chain["cam0"])
    print(f"{sequence_name(run_dir)}: {len(images['cam0'])}/{len(images['cam1'])} images, {len(imu)} IMU samples")
    print(gravity_check_line(sequence_name(run_dir), imu, gt))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", type=Path)
    args = ap.parse_args()
    runs = args.runs or sorted(p.parent for p in (large_data_dir() / "hilti2026" / "data").glob("*/*/*/rosbag"))
    if not runs:
        raise SystemExit("no Hilti 2026 runs; fetch them with scripts/data/fetch_hilti2026.sh")
    for r in runs:
        convert(r)


if __name__ == "__main__":
    main()
