"""Reprojection check of a track against known camera poses."""

import unittest

import numpy as np

from first_update_check import OUTLIER_PX, Camera, check_track

CAMERA = Camera(np.array([[400.0, 0.0, 320.0], [0.0, 400.0, 240.0], [0.0, 0.0, 1.0]]), np.zeros(4), np.eye(4))


def sideways_poses() -> np.ndarray:
    """Five camera poses, 1 cm apart along x."""
    poses = np.tile(np.eye(4), (5, 1, 1))
    poses[:, 0, 3] = 0.01 * np.arange(5)
    return poses


def track_of(point: np.ndarray, poses: np.ndarray) -> dict[int, np.ndarray]:
    seen = point - poses[:, :3, 3]
    uv = seen[:, :2] / seen[:, 2:] * 400.0 + [320.0, 240.0]
    return dict(enumerate(uv))


class FirstUpdateCheck(unittest.TestCase):
    def test_a_true_track_reprojects_and_has_its_parallax(self) -> None:
        poses = sideways_poses()

        _, _, parallax, error = check_track(CAMERA, poses, track_of(np.array([0.0, 0.0, 1.0]), poses))

        self.assertLess(error, 1e-6)
        self.assertAlmostEqual(parallax, np.degrees(np.arctan(0.04)), places=6)

    def test_a_track_that_jumps_is_an_outlier(self) -> None:
        poses = sideways_poses()
        track = track_of(np.array([0.0, 0.0, 1.0]), poses)
        track[2] = track[2] + [0.0, 20.0]

        self.assertGreater(check_track(CAMERA, poses, track)[3], OUTLIER_PX)


if __name__ == "__main__":
    unittest.main()
