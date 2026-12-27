"""Constant ground-truth offsets found again in synthetic attitudes."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from attitude_offset import UP, Attitudes, covered, fit_frames, fit_shift, rms_tilt_deg


def attitudes_with(shift: float, world: Rotation, body: Rotation) -> Attitudes:
    """Estimates of a tumbling motion whose ground truth has the given offsets."""
    t = np.arange(0.0, 20.0, 0.005)
    motion = np.stack([0.8 * np.sin(1.3 * t), 0.6 * np.sin(2.1 * t), 0.5 * t], axis=1)
    truth = Slerp(t, Rotation.from_rotvec(motion))
    t_est = t[20:-20:10]
    return Attitudes(t_est, (world * truth(t_est + shift) * body.inv()).inv().apply(UP), truth)


class AttitudeOffset(unittest.TestCase):
    def test_skips_images_next_to_a_ground_truth_gap(self) -> None:
        t_reference = np.concatenate([np.arange(0.0, 1.0, 0.01), np.arange(2.0, 3.0, 0.01)])

        mask = covered(np.array([0.5, 0.98, 1.5, 2.01, 2.5, 5.0]), t_reference)

        self.assertEqual(mask.tolist(), [True, False, False, False, True, False])

    def test_finds_a_clock_shift(self) -> None:
        attitudes = attitudes_with(0.004, Rotation.identity(), Rotation.identity())

        self.assertAlmostEqual(fit_shift(attitudes), 0.004, places=4)

    def test_finds_a_tilted_world_and_a_turned_body(self) -> None:
        world = Rotation.from_rotvec([0.01, -0.005, 0.0])
        body = Rotation.from_rotvec([0.0, 0.01, -0.04])
        attitudes = attitudes_with(0.0, world, body)

        offsets = fit_frames(attitudes, 0.0)

        self.assertLess(rms_tilt_deg(attitudes, offsets), 1e-3)
        np.testing.assert_allclose(offsets.body.as_rotvec(), body.as_rotvec(), atol=1e-4)
        np.testing.assert_allclose(offsets.world_up, world.inv().apply(UP), atol=1e-4)


if __name__ == "__main__":
    unittest.main()
