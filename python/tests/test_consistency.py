"""Tests of the accuracy and consistency table."""

import tempfile
import unittest
from pathlib import Path

from msckf_gates.stage3_consistency import RunScore, score_run, summary_row


class ConsistencyTest(unittest.TestCase):
    def test_nees_is_per_degree_of_freedom(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            run_dir = Path(folder)
            (run_dir / "eval").mkdir()
            (run_dir / "eval" / "metrics.csv").write_text("ate_rmse_m,ate_rot_rmse_deg\n0.1,2\n")
            (run_dir / "frames.csv").write_text(
                "rows,nis,rejected_chi2,used,nees_yaw,nees_pos\n10,5,1,9,2,6\n10,5,1,9,4,12\n0,0,0,0,nan,nan\n"
            )

            score = score_run(run_dir)

        self.assertEqual(score, RunScore(0.1, 2.0, 0.5, 0.1, 3.0, 3.0))

    def test_row_shows_the_median_and_the_worst_nees(self) -> None:
        scores = [RunScore(0.1, 1.0, 0.1, 0.0, nees, 2 * nees) for nees in (1.0, 2.0, 30.0)]
        self.assertTrue(summary_row("ours", scores).endswith("| 2.0 / 30 | 4.0 / 60 |"))


if __name__ == "__main__":
    unittest.main()
