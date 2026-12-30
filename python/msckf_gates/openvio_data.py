"""Inputs of the OpenVIO comparison (stage3_openvio): our sequences in the
folder layout OpenVIO reads, and its settings for UZH-FPV and LaMAria, which it
ships none for.

A prepared sequence is <MSCKF_DATA>/openvio/<name>/mav0 with links to the
images and OpenVIO's own text files (its scripts/python/prepare_asl_dataset.py);
the datasets themselves are not written to.

UZH-FPV starts from OpenVIO's TUM-VI config (the same lens model). The
calibration is the dataset's, the IMU noise the one msckf_x uses
(config/uzh_fpv_imu.yaml). Method settings change only where OpenVIO's docs
say how: pixel values scale with the focal length, and a drone may start at
rest, so the still / moving test, the landmark losses searched again and the
missing depth limit of landmarks are those of its drone configs (euroc.yaml,
panoair.yaml). LaMAria (handheld, pinhole images) also starts from the TUM-VI
config, with its own calibration and datasheet IMU noise.
"""

import json
from pathlib import Path

import numpy as np
import yaml

from euroc_layout import link
from msckf_gates.common import data_dir
from msckf_gates.sequences import UZH_FPV_IMU, Sequence
from msckf_gates.stage3_baselines import euroc_dir, lamaria_camchain, lamaria_imuchain
from uzh_fpv_to_euroc import calibration_dir, load_camchain

REFERENCE_FOCAL_PX = 204.0  # pixels per radian of config/panoair.yaml, which the scaled values refer to


def prepared_dir(seq: Sequence) -> Path:
    return data_dir() / "openvio" / seq.name / "mav0"


def uzh_calibration(seq: Sequence) -> dict:
    return load_camchain(calibration_dir(euroc_dir(seq)))["cam0"]


def link_images(seq: Sequence, cam: Path, shift_ns: int) -> None:
    """Links the images under names that sort by time, as OpenVIO reads them: UZH-FPV names its images by index, and
    LaMAria's times gain a digit within a recording. shift_ns puts the times on the IMU clock."""
    source = euroc_dir(seq) / "mav0" / "cam0"
    (cam / "data").mkdir(parents=True, exist_ok=True)
    rows = [line.split(",") for line in (source / "data.csv").read_text().splitlines() if not line.startswith("#")]
    times = [int(stamp) + shift_ns for stamp, _ in rows]
    digits = len(str(max(times)))
    stamps = [str(t).zfill(digits) for t in times]
    for stamp, (_, name) in zip(stamps, rows):
        link(source / "data" / name, cam / "data" / f"{stamp}.png")
    (cam / "data.csv").write_text("#timestamp [ns],filename\n" + "".join(f"{t},{t}.png\n" for t in stamps))


def link_dataset(seq: Sequence) -> Path:
    """The sequence folder OpenVIO's preparation script completes."""
    mav, source = prepared_dir(seq), euroc_dir(seq) / "mav0"
    mav.mkdir(parents=True, exist_ok=True)
    link(source / "imu0", mav / "imu0")
    if seq.name.startswith("uzh_"):
        link_images(seq, mav / "cam0", round(float(uzh_calibration(seq)["timeshift_cam_imu"]) * 1e9))
    elif seq.name.startswith("lamaria_"):
        link_images(seq, mav / "cam0", 0)
    else:
        link(source / "cam0", mav / "cam0")
    return mav.parent


def provenance(seq: Sequence) -> str:
    """What the prepared folder depends on; it is rebuilt when this changes."""
    source = euroc_dir(seq).resolve()
    inputs = [source / "mav0" / "cam0" / "data.csv", source / "mav0" / "imu0" / "data.csv"]
    lines = [str(source), *(f"{p.stat().st_size} {p.stat().st_mtime_ns}" for p in inputs)]
    if seq.name.startswith("uzh_"):
        lines.append(f"timeshift_cam_imu {uzh_calibration(seq)['timeshift_cam_imu']}")
    return "\n".join(lines) + "\n"


def uzh_settings(seq: Sequence) -> dict[str, object]:
    """OpenVIO options for a UZH-FPV flight, on top of its config/tum_vi.yaml."""
    camera = uzh_calibration(seq)
    imu_from_camera = np.linalg.inv(np.array(camera["T_cam_imu"], dtype=np.float64)).tolist()
    return {
        **sensor_settings(camera, imu_from_camera, yaml.safe_load(UZH_FPV_IMU.read_text())),
        "landmark_tracker.loss_reasons": 42,
        "estimator.landmark_max_linearity": 0.0,
        "initializer.excitation_accel_std": 1.5,
        "initializer.rotation_compensated_disparity": 0,
    }


def lamaria_settings(seq: Sequence) -> dict[str, object]:
    """OpenVIO options for a LaMAria recording, on top of its config/tum_vi.yaml."""
    data = euroc_dir(seq)
    calib = json.loads((data / "pinhole_calibrations" / f"{data.name}.json").read_text())
    camera = lamaria_camchain(calib, seq)["cam0"]
    return {
        "camera.model": "PINHOLE_RADTAN",
        **sensor_settings(camera, camera["T_imu_cam"], lamaria_imuchain(calib, seq)["imu0"]),
        "imu.gravity_magnitude": calib["imu0"]["gravity_magnitude"],
    }


def sensor_settings(camera: dict, imu_from_camera: list[list[float]], noise: dict) -> dict[str, object]:
    """The options that follow from the calibration, with the pixel values scaled by the focal length."""
    scale = float(camera["intrinsics"][0]) / REFERENCE_FOCAL_PX
    width, height = camera["resolution"]
    return {
        "camera.width": width,
        "camera.height": height,
        "camera.params": [*camera["intrinsics"], *camera["distortion_coeffs"]],
        "rig.imu_from_camera": imu_from_camera,
        "imu.gyro_noise": noise["gyroscope_noise_density"],
        "imu.accel_noise": noise["accelerometer_noise_density"],
        "imu.gyro_walk": noise["gyroscope_random_walk"],
        "imu.accel_walk": noise["accelerometer_random_walk"],
        "feature_tracker.grid_cols": width // 64,
        "feature_tracker.grid_rows": -(-height // 64),
        "landmark_tracker.search_radius": round(5.0 * scale, 1),
        "initializer.max_still_disparity": round(10.0 * scale, 1),
    }


def options(settings: dict[str, object]) -> list[str]:
    """Settings as OpenVIO's command-line overrides."""
    return [f"--{key}={value}" for key, value in settings.items()]
