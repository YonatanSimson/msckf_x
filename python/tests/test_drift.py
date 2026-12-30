"""Tests of the yaw drift and scale error over path segments."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from msckf_gates.drift import drift, drift_of_run
from start_metrics import Poses


def true_poses() -> Poses:
    """100 m along a winding path."""
    t = np.linspace(0.0, 100.0, 2001)
    p = np.column_stack([t, 3.0 * np.sin(0.3 * t), np.cos(0.2 * t)])
    return Poses(t, p, Rotation.from_euler("zyx", np.column_stack([np.sin(t), 0.2 * np.cos(t), 0.1 * np.sin(2 * t)])))


class DriftTest(unittest.TestCase):
    def test_another_north_is_no_drift(self) -> None:
        truth, turn = true_poses(), Rotation.from_euler("z", 90, degrees=True)

        found = drift(Poses(truth.t, turn.apply(truth.p) + 5.0, turn * truth.R), truth)

        self.assertAlmostEqual(found.yaw_deg_per_100m, 0.0, places=6)
        self.assertAlmostEqual(found.scale_pct, 0.0, places=6)

    def test_yaw_that_grows_with_the_path_is_found(self) -> None:
        truth = true_poses()
        path = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(truth.p, axis=0), axis=1))])

        found = drift(
            Poses(truth.t, truth.p, Rotation.from_euler("z", 0.03 * path[:, None], degrees=True) * truth.R), truth
        )

        self.assertAlmostEqual(found.yaw_deg_per_100m, 3.0, places=4)

    def test_a_constant_scale_error_is_no_scale_drift(self) -> None:
        truth = true_poses()

        found = drift(Poses(truth.t, 0.95 * truth.p, truth.R), truth)

        self.assertAlmostEqual(found.scale_pct, 5.0, places=6)
        self.assertAlmostEqual(found.scale_change_pct, 0.0, places=6)

    def test_a_scale_that_changes_halfway_is_scale_drift(self) -> None:
        truth = true_poses()
        path = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(truth.p, axis=0), axis=1))])
        middle = int(np.searchsorted(path, path[-1] / 2.0))
        p = truth.p.copy()
        p[middle:] = p[middle] + 1.04 * (p[middle:] - p[middle])

        self.assertAlmostEqual(drift(Poses(truth.t, p, truth.R), truth).scale_change_pct, 4.0, places=6)

    def test_position_drift_across_a_hole_is_not_taken_for_scale(self) -> None:
        truth = true_poses()
        seen = (truth.t < 40.0) | (truth.t > 60.0)
        moved = truth.p + np.where(truth.t[:, None] > 50.0, 5.0, 0.0)

        found = drift(Poses(truth.t, moved, truth.R), Poses(truth.t[seen], truth.p[seen], truth.R[seen]))

        self.assertAlmostEqual(found.scale_pct, 0.0, places=6)
        self.assertTrue(np.isnan(found.scale_change_pct))

    def test_a_trajectory_that_never_moves_has_no_drift_values(self) -> None:
        truth = true_poses()
        still = Poses(truth.t, np.zeros_like(truth.p), truth.R)

        self.assertTrue(np.isnan(drift(still, still).yaw_deg_per_100m))


class DriftOfRunTest(unittest.TestCase):
    def test_a_late_ground_truth_is_corrected(self) -> None:
        truth, delay = true_poses(), 0.0125
        with tempfile.TemporaryDirectory() as folder:
            gt = Path(folder) / "gt.csv"
            late_ns, q = 1e9 * (truth.t + delay), truth.R.as_quat()
            np.savetxt(gt, np.column_stack([late_ns, truth.p, q[:, 3], q[:, :3]]), delimiter=",", fmt="%.12f")
            np.savetxt(Path(folder) / "est.txt", np.column_stack([truth.t, truth.p, q]), fmt="%.12f")

            self.assertAlmostEqual(drift_of_run(Path(folder), gt, delay).yaw_deg_per_100m, 0.0, places=3)
