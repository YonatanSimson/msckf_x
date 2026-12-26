"""White-noise densities an IMU shows at rest, to check published ones.

For each EuRoC-layout sequence: the quietest --window seconds (by gyro
variance) of the first --search seconds, and from it the gyro and accelerometer
densities, from the differences of consecutive samples and from those of 0.1 s
means (which also see vibration and slow wander). Only a lower limit for
flight, where motors shake the IMU.

  python python/imu_rest_noise.py SEQUENCE_DIR...
"""

import argparse
from pathlib import Path

import numpy as np

MEAN_LENGTH = 0.1  # s


def quietest(imu: np.ndarray, samples: int) -> np.ndarray:
    """The `samples` consecutive rows (t, gyro, acc) with the smallest gyro variance."""
    starts = range(0, len(imu) - samples + 1, max(1, samples // 20))
    best = min(starts, key=lambda i: float(imu[slice(i, i + samples), 1:4].var(0).sum()))
    return imu[slice(best, best + samples)]


def density(x: np.ndarray, dt: float) -> float:
    """White-noise density per axis (RMS over the axes) of samples dt apart, from their differences."""
    return float(np.sqrt(np.mean(np.diff(x, axis=0) ** 2) / 2.0 * dt))


def block_means(x: np.ndarray, length: int) -> np.ndarray:
    return x[: len(x) // length * length].reshape(-1, length, x.shape[1]).mean(1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sequences", type=Path, nargs="+")
    ap.add_argument("--window", type=float, default=2.0, help="s")
    ap.add_argument("--search", type=float, default=20.0, help="s from the start")
    args = ap.parse_args()
    print("sequence: gyro rad/s/sqrt(Hz) by samples, by 0.1 s means; accelerometer m/s^2/sqrt(Hz), the same")
    for seq in args.sequences:
        imu = np.loadtxt(
            seq / "mav0" / "imu0" / "data.csv", delimiter=",", comments="#", max_rows=int(args.search * 1000)
        )
        imu[:, 0] = (imu[:, 0] - imu[0, 0]) * 1e-9
        dt = float(np.median(np.diff(imu[:, 0])))
        still = quietest(imu[imu[:, 0] < args.search], int(args.window / dt))
        n = int(MEAN_LENGTH / dt)
        cells = [(density(x, dt), density(block_means(x, n), n * dt)) for x in (still[:, 1:4], still[:, 4:7])]
        print(f"{seq.name}: " + "; ".join(f"{a:.5f}, {b:.5f}" for a, b in cells))


if __name__ == "__main__":
    main()
