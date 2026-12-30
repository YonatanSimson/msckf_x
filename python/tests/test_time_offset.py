"""Test of the clock offset between a trajectory and its ground truth."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from time_offset import time_offset


def write_poses(path: Path, t: np.ndarray, attitudes: Rotation) -> None:
    np.savetxt(path, np.column_stack([t, np.zeros((len(t), 3)), attitudes.as_quat()]), fmt="%.12f")


class TimeOffsetTest(unittest.TestCase):
    def test_a_late_ground_truth_is_found_in_spite_of_another_global_frame(self) -> None:
        def attitude(t: np.ndarray) -> Rotation:
            return Rotation.from_euler("zyx", np.column_stack([np.sin(t), np.sin(1.7 * t), np.cos(2.3 * t)]))

        t = np.arange(0.0, 20.0, 0.05)
        with tempfile.TemporaryDirectory() as folder:
            gt, est = Path(folder) / "gt.txt", Path(folder) / "est.txt"
            write_poses(gt, t + 0.012, attitude(t))
            write_poses(est, t[::2], Rotation.from_euler("z", 1.0) * attitude(t[::2]))

            self.assertAlmostEqual(time_offset(est, gt), 0.012, delta=5e-4)
