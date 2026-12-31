"""Tests of the landmark study's tables."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from msckf_gates import stage3_sim_landmarks as study


class SimLandmarksTest(unittest.TestCase):
    def test_only_the_straight_after_the_start_counts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            header = "run,t,id,angle_deg,range_error,range_sigma,nees\n"
            (Path(tmp) / "landmarks.csv").write_text(header + "1,10,7,5,0,1,9\n1,19,8,5,0,1,3\n1,33,9,5,0,1,9\n")
            (Path(tmp) / "epochs.csv").write_text("run,t\n1,9\n1,9.05\n")

            kept = study.on_straight(study.read_landmarks([Path(tmp)]))

            self.assertEqual(kept[:, 5].tolist(), [3.0])

    def test_results_of_another_command_are_not_reused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "epochs.csv").write_text("run,t\n")
            (Path(tmp) / "run.log").write_text("$ sim --duration 30\nout\n")

            self.assertTrue(study.finished(Path(tmp), ["sim", "--duration", 30]))
            self.assertFalse(study.finished(Path(tmp), ["sim", "--duration", 60]))

    def test_landmarks_are_grouped_by_angle(self) -> None:
        rows = [[1, 5, 5, 0.2, 0.1, 2], [1, 5, 9, -0.2, 0.1, 4], [1, 5, 50, 0.1, 0.1, 7]]

        table = study.angle_rows(np.array(rows, dtype=float))

        self.assertEqual(table, ["| 0-10 | 2 | 3.0 | 2.00 | 10.0 |", "| 45-90 | 1 | 7.0 | 1.00 | 10.0 |"])


if __name__ == "__main__":
    unittest.main()
