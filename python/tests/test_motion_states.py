"""Tests of the scores of the filter's motion states."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from msckf_gates import motion_states as states
from start_metrics import Poses

T = np.arange(0.0, 20.0, 0.05)


def drive(speed: np.ndarray, yaw_rate: float) -> Poses:
    """Along the heading, from the origin."""
    yaw = yaw_rate * T
    step = 0.05 * speed[:, None] * np.column_stack([np.cos(yaw), np.sin(yaw), np.zeros_like(yaw)])
    return Poses(T, np.cumsum(step, axis=0), Rotation.from_rotvec(np.outer(yaw, [0.0, 0.0, 1.0])))


LATER = T[T > 2.0]


class MotionStatesTest(unittest.TestCase):
    def test_constant_speed_without_turning_is_straight(self) -> None:
        truth = drive(np.ones_like(T), 0.0)

        self.assertTrue(np.all(states.true_straight(truth, LATER) == states.YES))
        self.assertTrue(np.all(states.true_still(truth, LATER) == states.NO))

    def test_a_turn_is_not_straight(self) -> None:
        truth = drive(np.ones_like(T), 0.3)

        self.assertTrue(np.all(states.true_straight(truth, LATER) == states.NO))

    def test_a_slight_bend_is_in_between(self) -> None:
        truth = drive(np.ones_like(T), 0.07)

        self.assertTrue(np.all(states.true_straight(truth, LATER) == states.BETWEEN))

    def test_rest_is_still_and_not_straight(self) -> None:
        truth = drive(np.zeros_like(T), 0.0)

        self.assertTrue(np.all(states.true_still(truth, LATER) == states.YES))
        self.assertTrue(np.all(states.true_straight(truth, LATER) == states.NO))

    def test_score_measures_late_entry_and_late_exit(self) -> None:
        t = np.arange(0.0, 10.0, 0.5)
        true = np.where((t >= 2.0) & (t < 6.0), states.YES, states.NO)
        claimed = (t >= 3.0) & (t < 7.0)

        s = states.score(t, true, claimed)

        self.assertEqual((s.true_images, s.found, s.wrong, s.switches), (8, 6, 2, 1))
        self.assertEqual(s.delays, [1.0])
        self.assertEqual(s.late_exits, [1.0])

    def test_a_known_stay_must_be_followed_to_its_end(self) -> None:
        t = np.arange(0.0, 9.0, 0.1)
        true = np.where(t < 3.0, states.STILL, np.where(t < 6.0, states.DYNAMIC, states.STRAIGHT))
        chosen = np.where(t < 4.0, states.STILL, np.where(t < 8.0, states.DYNAMIC, states.STRAIGHT))

        self.assertEqual(states.missed_stays(t, true, chosen, states.STILL), ([], 1))
        self.assertEqual(states.missed_stays(t, true, chosen, states.DYNAMIC), ([], 1))
        missed, known = states.missed_stays(t, true, chosen, states.STRAIGHT)
        self.assertEqual((len(missed), known), (1, 1))

    def test_a_short_dropout_is_forgiven_and_a_long_one_is_not(self) -> None:
        t = np.arange(0.0, 6.0, 0.05)
        true = np.full(len(t), states.STILL)

        for length, misses in ((0.1, 0), (1.0, 1)):
            chosen = np.where((t >= 2.0) & (t < 2.0 + length), states.DYNAMIC, states.STILL)
            self.assertEqual(len(states.missed_stays(t, true, chosen, states.STILL)[0]), misses)

    def test_a_dropout_of_exactly_the_limit_is_forgiven(self) -> None:
        t = 1.4e9 + np.arange(0.0, 6.0, 0.05)
        chosen = np.full(len(t), states.STILL)
        chosen[60:64] = states.DYNAMIC

        self.assertEqual(states.missed_stays(t, np.full(len(t), states.STILL), chosen, states.STILL), ([], 1))

    def test_a_stay_ends_where_the_truth_pauses(self) -> None:
        t = np.concatenate([np.arange(0.0, 4.0, 0.05), np.arange(90.0, 94.0, 0.05)])
        true = np.full(len(t), states.DYNAMIC)
        chosen = true.copy()
        chosen[79] = states.STRAIGHT

        self.assertEqual(states.missed_stays(t, true, chosen, states.DYNAMIC), ([], 2))

    def test_turning_on_the_spot_is_clearly_not_still(self) -> None:
        self.assertTrue(np.all(states.true_still(drive(np.zeros_like(T), 1.0), LATER) == states.NO))

    def test_true_motion_names_rest_turn_and_straight(self) -> None:
        for truth, name in (
            (drive(np.zeros_like(T), 0.0), states.STILL),
            (drive(np.ones_like(T), 0.3), states.DYNAMIC),
            (drive(np.ones_like(T), 0.0), states.STRAIGHT),
        ):
            self.assertTrue(np.all(states.true_motion(truth, LATER) == name), name)

    def test_switches_are_found_by_where_they_come_from(self) -> None:
        names = np.array(["other", "straight", "straight", "still", "other", "straight"])

        self.assertEqual(states.switch_images(names, "straight").tolist(), [1, 5])
        self.assertEqual(states.switch_images(names, "still", "straight").tolist(), [3])

    def test_a_stay_never_found_has_no_finite_delay(self) -> None:
        t = np.arange(0.0, 5.0, 0.5)

        s = states.score(t, np.full(len(t), states.YES), np.zeros(len(t), dtype=bool))

        self.assertEqual(s.delays, [float("inf")])


if __name__ == "__main__":
    unittest.main()
