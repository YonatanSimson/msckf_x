"""The start benchmark's tables."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from msckf_gates.stage3_start import OURS, Start, compared_table, start_from
from start_metrics import Poses, StartScore, read_tum


def scored(ate_m: float) -> Start:
    return Start(1.0, "", StartScore(ate_m, 0.0, 0.0, 0.0))


def still(seconds: float) -> Poses:
    t = np.arange(0.0, seconds, 0.05)
    return Poses(t, np.zeros((len(t), 3)), Rotation.from_euler("z", np.zeros((len(t), 1))))


class ComparedTable(unittest.TestCase):
    def test_a_recording_without_a_start_is_tried_but_not_measured(self) -> None:
        ours = {"tumvi_a": scored(0.1), "tumvi_b": scored(9.0)}

        table = compared_table({OURS: ours, "other": {"tumvi_a": scored(0.2), "tumvi_b": Start(float("nan"))}})

        theirs_row, ours_row = [[c.strip() for c in line.split("|")[2:]] for line in table.splitlines()[-2:]]
        self.assertEqual(theirs_row[:4], ["2", "1", "0", "1"])
        self.assertEqual((theirs_row[5], ours_row[5]), ("0.200", "0.100"))


class StartFrom(unittest.TestCase):
    def test_a_trajectory_that_ends_early_has_stopped(self) -> None:
        start = start_from(still(5.0), -1.0, still(20.0))

        self.assertEqual((start.wait_s, start.score, start.stopped), (1.0, None, True))

    def test_missing_ground_truth_is_not_a_stop(self) -> None:
        truth = still(20.0)

        start = start_from(still(20.0), 0.0, Poses(truth.t + 5.0, truth.p, truth.R))

        self.assertEqual((start.score, start.stopped), (None, False))


class ReadTum(unittest.TestCase):
    def test_a_file_with_only_a_header_is_an_error(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "est.txt"
            path.write_text("# t x y z qx qy qz qw\n")

            with self.assertRaisesRegex(ValueError, "no poses"):
                read_tum(path)


if __name__ == "__main__":
    unittest.main()
