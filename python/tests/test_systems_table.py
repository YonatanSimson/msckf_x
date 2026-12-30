"""Tests of the ATE, ARE and NEES table of all systems."""

import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from msckf_gates.drift import Drift
from msckf_gates.heading import Heading
from msckf_gates.stage3_systems_table import (
    Score,
    Truth,
    common_headings,
    common_names,
    drift_names,
    openvio_command,
    our_score,
    require_same_poses,
    summary_row,
)

DONE = Score(0.1, 1.0, 2.0, 2.5, 3.0)
LOST = Score(math.inf)


class CommonNamesTest(unittest.TestCase):
    def test_a_system_that_finished_fewer_than_half_does_not_shrink_the_set(self) -> None:
        names = ["a", "b", "c"]
        table = {
            "ours": dict.fromkeys(names, DONE),
            "loses one": {"a": DONE, "b": DONE, "c": LOST},
            "loses two": {"a": LOST, "b": LOST, "c": DONE},
        }

        self.assertEqual(common_names(table, names), ["a", "b"])


class CommonHeadingsTest(unittest.TestCase):
    def test_a_system_that_misses_a_common_sequence_has_none(self) -> None:
        scores = {"a": Score(0.1, 1.0, heading=Heading(1.0, 1.0, 1.0)), "b": LOST}

        self.assertEqual(common_headings(scores, ["a", "b"]), [])


class DriftNamesTest(unittest.TestCase):
    def test_a_sequence_without_drift_in_one_system_counts_for_none(self) -> None:
        measured, unmeasured = (Score(0.1, 1.0, drift=Drift(1.0, 1.0, change)) for change in (1.0, math.nan))
        table = {"x": {"a": measured, "b": measured}, "y": {"a": measured, "b": unmeasured}}

        self.assertEqual(drift_names(table, ["a", "b"]), ["a"])


class SummaryRowTest(unittest.TestCase):
    def test_a_system_without_all_common_sequences_shows_only_its_count(self) -> None:
        self.assertEqual(
            summary_row("x", {"a": DONE, "b": LOST}, ["a", "b"], []), "| x | 1 of 2 | - | - | - | - | - | - | - | - |"
        )

    def test_a_system_without_covariance_still_has_its_errors(self) -> None:
        self.assertEqual(
            summary_row("x", {"a": Score(0.1, 1.0, drift=Drift(4.0, 0.5, 0.2))}, ["a"], ["a"]),
            "| x | 1 of 1 | 0.100 | 1.00 | 4.00 | 0.50 | 0.20 | - | - | - |",
        )


class OurScoreTest(unittest.TestCase):
    def test_errors_are_medians_and_nees_is_of_the_first_run(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            for variation, ate in (("1", 0.3), ("0.9", 0.1), ("1.1", 0.2)):
                run_dir = Path(folder) / f"a_x_{variation}"
                (run_dir / "eval").mkdir(parents=True)
                (run_dir / "eval" / "metrics.csv").write_text(
                    f"error,ate_rmse_m,length_m,ate_rot_rmse_deg\n,{ate},100,{10 * ate}\n"
                )
                (run_dir / "frames.csv").write_text(f"nees_yaw,nees_tilt,nees_pos,yaw_err_deg\n{ate},4,6,nan\n")

            with patch("msckf_gates.stage3_systems_table.drift_of_run", return_value=Drift(4.0, 0.5, 0.2)):
                score = our_score(Path(folder), "x", "a", Truth(Path("gt.csv"), 0.0))

            self.assertEqual(score, Score(0.2, 2.0, 0.3, 2.0, 2.0, None, Drift(4.0, 0.5, 0.2)))


class RequireSamePosesTest(unittest.TestCase):
    def test_a_different_position_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            repeated, scored = Path(folder) / "repeated.txt", Path(folder) / "scored.txt"
            scored.write_text("1 0 0 0 0 0 0 1\n2 1 0 0 0 0 0 1\n")
            repeated.write_text("1 0 0 0 0 0 0 1 9 9\n2 1.01 0 0 0 0 0 1 9 9\n")

            with self.assertRaises(RuntimeError):
                require_same_poses(repeated, scored)


class OpenvioCommandTest(unittest.TestCase):
    def test_keeps_the_options_of_the_scored_run(self) -> None:
        made = "vio odometry --dataset_path D --config_path C --output_path E '--camera.params=[1, 2]'\ncommit x\n"

        command = openvio_command(made, Path("new.txt"))

        self.assertEqual(command[1:], ["D", "C", "new.txt", "camera.params=[1, 2]"])


if __name__ == "__main__":
    unittest.main()
