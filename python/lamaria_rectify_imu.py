#!/usr/bin/env python3
"""Applies Aria's factory IMU calibration to converted LaMAria sequences
(python/lamaria_to_euroc.py), as copies that share the images:

  <lamaria>/rectified/<seq>/mav0/imu0/data.csv     R^-1 (raw - b), per sensor
  <lamaria>/rectified/<seq>/...                    links to everything else

LaMAria ships raw IMU samples. The factory model of each sensor is
raw = R real + b: scale and misalignment R, and a constant bias b. It is in
raw/<seq>.vrs (scripts/data/fetch_lamaria.sh -r), read here with
projectaria_tools. The IMU is the right one, the body frame of the dataset.

The factory's time offsets (3 to 4 ms) are not applied: their sign is not
documented, and the filter estimates the camera's time offset. Prints the mean
world-frame specific force before and after; (0, 0, 9.8) is right.

    python python/lamaria_rectify_imu.py [SEQ_DIR...]

SEQ_DIR defaults to R_01 to R_13.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from projectaria_tools.core import data_provider

from euroc_layout import gravity_check_line, link, write_imu_csv
from msckf_gates.common import large_data_dir
from msckf_gates.sequences import LAMARIA, LAMARIA_LONG

IMU = "imu-right"


@dataclass(frozen=True)
class SensorModel:
    """raw = rectification * real + bias."""

    rectification: np.ndarray
    bias: np.ndarray

    def real(self, raw: np.ndarray) -> np.ndarray:
        """The corrected samples of raw, n x 3."""
        return np.linalg.solve(self.rectification, (raw - self.bias).T).T


def factory_models(vrs: Path) -> tuple[SensorModel, SensorModel]:
    """Gyroscope and accelerometer."""
    provider = data_provider.create_vrs_data_provider(str(vrs))
    if provider is None:
        raise RuntimeError(f"cannot read {vrs}")
    imu = provider.get_device_calibration().get_imu_calib(IMU)
    models = (imu.get_gyro_model(), imu.get_accel_model())
    gyro, acc = (SensorModel(np.array(m.get_rectification()), np.array(m.get_bias())) for m in models)
    return gyro, acc


def rectified_samples(raw: np.ndarray, gyro: SensorModel, acc: SensorModel) -> np.ndarray:
    """Rows t, gyroscope, accelerometer."""
    return np.column_stack([raw[:, 0], gyro.real(raw[:, 1:4]), acc.real(raw[:, 4:7])])


def rectify(seq_dir: Path, out: Path) -> None:
    (out / "mav0" / "imu0").mkdir(parents=True, exist_ok=True)
    for name in ("mav0/cam0", "mav0/cam1", "mav0/imu0/sensor.yaml", "gt_imu.csv", "pinhole_calibrations"):
        link(seq_dir / name, out / name)
    raw = np.loadtxt(seq_dir / "mav0" / "imu0" / "data.csv", delimiter=",", comments="#")
    samples = rectified_samples(raw, *factory_models(seq_dir / "raw" / f"{seq_dir.name}.vrs"))
    write_imu_csv(samples, out / "mav0" / "imu0" / "data.csv")
    truth = np.loadtxt(seq_dir / "gt_imu.csv", delimiter=",", comments="#")
    print(gravity_check_line(f"{seq_dir.name} raw", raw, truth))
    print(gravity_check_line(f"{seq_dir.name} rectified", samples, truth))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sequences", nargs="*", type=Path)
    root = large_data_dir() / "lamaria"
    for seq_dir in ap.parse_args().sequences or [root / "training" / name for name in [*LAMARIA, *LAMARIA_LONG]]:
        rectify(seq_dir, root / "rectified" / seq_dir.name)


if __name__ == "__main__":
    main()
