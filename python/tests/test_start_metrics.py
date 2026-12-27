"""Scores of a trajectory's first seconds."""

import math
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from start_metrics import Poses, score_start

TIMES = np.arange(0.0, 20.0, 0.05)


def circle(times: np.ndarray = TIMES) -> Poses:
    """A turning walk on a 1 m circle."""
    angle = 0.8 * times
    p = np.column_stack([np.cos(angle), np.sin(angle), 0.1 * np.sin(3.0 * times)])
    return Poses(times, p, Rotation.from_euler("z", angle[:, None]))


class ScoreStart(unittest.TestCase):
    def test_a_yawed_and_shifted_copy_is_perfect(self) -> None:
        truth = circle()
        turn = Rotation.from_euler("z", 1.0)

        score = score_start(Poses(truth.t, turn.apply(truth.p) + [3.0, -2.0, 1.0], turn * truth.R), truth)

        assert score is not None
        np.testing.assert_allclose([score.ate_m, score.tilt_deg, score.velocity_mps, score.scale_error], 0, atol=1e-6)

    def test_a_scaled_copy_has_that_scale_error(self) -> None:
        truth = circle()

        score = score_start(Poses(truth.t, 1.2 * truth.p, truth.R), truth)

        assert score is not None
        self.assertAlmostEqual(score.scale_error, 0.2)

    def test_a_tilted_start_has_that_tilt(self) -> None:
        truth = circle()

        score = score_start(Poses(truth.t, truth.p, Rotation.from_euler("x", 2.0, degrees=True) * truth.R), truth)

        assert score is not None
        self.assertAlmostEqual(score.tilt_deg, 2.0)

    def test_errors_after_the_span_do_not_count(self) -> None:
        truth = circle()
        late = np.where(truth.t[:, None] > 10.5, 5.0, 0.0)

        score = score_start(Poses(truth.t, truth.p + late, truth.R), truth)

        assert score is not None
        self.assertLess(score.ate_m, 1e-9)

    def test_a_start_without_ground_truth_is_not_scored(self) -> None:
        self.assertIsNone(score_start(circle(), circle(TIMES[TIMES > 2.0])))

    def test_ground_truth_may_begin_just_after_the_start(self) -> None:
        self.assertIsNotNone(score_start(circle(), circle(TIMES[TIMES > 0.5])))

    def test_scale_is_not_measured_at_rest(self) -> None:
        still = Poses(TIMES, np.zeros((len(TIMES), 3)), Rotation.from_euler("z", np.zeros((len(TIMES), 1))))

        score = score_start(still, still)

        assert score is not None
        self.assertTrue(math.isnan(score.scale_error))


if __name__ == "__main__":
    unittest.main()
