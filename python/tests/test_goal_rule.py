"""Tests of the rule that ends stage 3."""

import math
import unittest

from msckf_gates.goal_rule import median, verdict

LOST = math.inf


class VerdictTest(unittest.TestCase):
    def test_an_equal_error_passes(self) -> None:
        self.assertTrue(verdict({"a": [1.0, 2.0, 3.0]}, {"a": [2.0, 2.0, 2.0]}).passed)

    def test_a_larger_mean_error_fails(self) -> None:
        self.assertFalse(verdict({"a": [2.0], "b": [1.0]}, {"a": [1.0], "b": [1.0]}).passed)

    def test_a_recording_we_lost_fails_however_good_the_others_are(self) -> None:
        result = verdict({"a": [0.1] * 3, "b": [0.1, LOST, LOST]}, {"a": [1.0] * 3, "b": [1.0] * 3})

        self.assertLess(result.ratio, 1.0)
        self.assertEqual(result.ours_lost, ["b"])
        self.assertFalse(result.passed)

    def test_one_lost_run_of_three_does_not_lose_the_recording(self) -> None:
        self.assertEqual(verdict({"a": [1.0, 2.0, LOST]}, {"a": [2.0] * 3}).ours_lost, [])

    def test_a_recording_openvins_lost_is_not_in_the_ratio(self) -> None:
        result = verdict({"a": [2.0], "b": [1.0]}, {"a": [1.0], "b": [LOST]})

        self.assertAlmostEqual(result.ratio, 2.0)
        self.assertEqual(result.compared, 1)

    def test_no_recording_in_common_does_not_pass(self) -> None:
        self.assertFalse(verdict({"a": [1.0]}, {"a": [LOST]}).passed)

    def test_different_recordings_are_refused(self) -> None:
        with self.assertRaises(ValueError):
            verdict({"a": [1.0]}, {"b": [1.0]})

    def test_the_interval_holds_the_ratio(self) -> None:
        low, high = verdict({"a": [1.0], "b": [3.0]}, {"a": [2.0], "b": [2.0]}).interval

        self.assertLess(low, math.sqrt(0.75))
        self.assertGreater(high, math.sqrt(0.75))


class MedianTest(unittest.TestCase):
    def test_an_even_number_of_runs_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            median([1.0, LOST])


if __name__ == "__main__":
    unittest.main()
