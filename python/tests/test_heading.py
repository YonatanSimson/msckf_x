"""Tests of the yaw error, the claimed sigma and the starting sigma."""

import unittest

from msckf_gates.heading import Heading, heading_of, heading_table


class HeadingOfTest(unittest.TestCase):
    def test_sigma_follows_from_error_and_nees(self) -> None:
        rows = [{"yaw_err_deg": "nan", "nees_yaw": "nan"}, {"yaw_err_deg": "-2", "nees_yaw": "4"},
                {"yaw_err_deg": "2", "nees_yaw": "1"}]  # fmt: skip

        heading = heading_of(rows)

        assert heading is not None
        self.assertAlmostEqual(heading.error_deg, 2.0)
        self.assertAlmostEqual(heading.start_deg, 1.0)
        self.assertAlmostEqual(heading.claimed_deg, 2.5**0.5)

    def test_a_run_without_ground_truth_has_none(self) -> None:
        self.assertIsNone(heading_of([{"yaw_err_deg": "nan", "nees_yaw": "nan"}]))


class HeadingTableTest(unittest.TestCase):
    def test_a_system_without_covariance_is_left_out(self) -> None:
        table = heading_table({"x": [Heading(1.0, 2.0, 3.0)], "visloc": []})

        self.assertIn("| x | 1.00 | 2.00 | 3.00 |", table)
        self.assertNotIn("visloc", table)
