"""Tests of the start study's tables."""

import unittest

from msckf_gates import stage1b_survey_start as study


def start(speed: float, ok: bool, velocity_err: float = 0.0) -> dict[str, str]:
    row = {"velocity_norm": str(speed), "ok": str(int(ok)), "velocity_err": str(velocity_err), "window": "0.5"}
    return row | {"velocity_nees": "3", "gravity_err_deg": "1", "scale_err_pct": "nan", "init": "", "reason": "scale"}


class SurveyStartTest(unittest.TestCase):
    def test_starts_are_split_by_the_true_speed(self) -> None:
        self.assertEqual([study.motion(start(v, True)) for v in (0.0, 0.3, 1.0)], list(study.MOTIONS))

    def test_errors_count_only_the_starts_that_succeeded(self) -> None:
        row = study.table_row("on a pass", [start(1.0, True, 0.1), start(1.0, False, 9.0)])

        self.assertIn("| 2 | 50 % |", row)
        self.assertIn("| 0.100 | 0.10 |", row)

    def test_a_group_without_success_has_no_errors(self) -> None:
        self.assertIn("| 1 | 0 % | - |", study.table_row("on a pass", [start(1.0, False)]))


if __name__ == "__main__":
    unittest.main()
