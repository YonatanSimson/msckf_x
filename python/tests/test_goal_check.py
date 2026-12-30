"""Tests of what the goal check counts as a finished run."""

import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from msckf_gates import sequences
from msckf_gates.common import basalt_flow_args
from msckf_gates.sequences import Sequence, grid_px, tracks_csv
from msckf_gates.stage3_goal_check import REPEATS, Repeat, ate_or_lost, attempt


def recording(root: Path) -> Sequence:
    """Ten seconds of images."""
    cam = root / "R" / "mav0" / "cam0"
    cam.mkdir(parents=True)
    (cam / "data.csv").write_text("#timestamp [ns],filename\n0,0.png\n10000000000,1.png\n")
    return sequences.converted("lamaria", [root / "R"])[0]


def scored_run(folder: Path, first_s: float, last_s: float) -> Path:
    (folder / "eval").mkdir(parents=True)
    (folder / "est.txt").write_text(f"# t tx ty tz qx qy qz qw\n{first_s} 0 0 0 0 0 0 1\n{last_s} 0 0 0 0 0 0 1\n")
    (folder / "eval" / "metrics.csv").write_text("ate_rmse_m,length_m,error\n0.1,100.0,\n")
    return folder


class LostRunTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.seq = recording(self.root)

    def test_a_run_to_the_end_keeps_its_error(self) -> None:
        self.assertAlmostEqual(ate_or_lost(self.seq, scored_run(self.root / "run", 4.0, 9.9)), 0.1)

    def test_a_run_that_stops_early_is_lost_however_accurate(self) -> None:
        self.assertEqual(ate_or_lost(self.seq, scored_run(self.root / "run", 0.0, 9.0)), math.inf)

    def test_a_run_that_starts_after_half_is_lost(self) -> None:
        self.assertEqual(ate_or_lost(self.seq, scored_run(self.root / "run", 6.0, 10.0)), math.inf)

    def test_a_diverged_run_is_lost(self) -> None:
        run = scored_run(self.root / "run", 0.0, 10.0)
        (run / "run.csv").write_text("t_init,init,images,diverged\n0.0,static,2,1\n")

        self.assertEqual(ate_or_lost(self.seq, run), math.inf)

    def test_a_run_without_output_is_lost(self) -> None:
        self.assertEqual(ate_or_lost(self.seq, self.root / "none"), math.inf)


class AttemptTest(unittest.TestCase):
    def test_a_failure_does_not_stop_the_other_runs(self) -> None:
        def fail(seq: Sequence, repeat: Repeat) -> None:
            raise OSError("disk")

        with tempfile.TemporaryDirectory() as tmp:
            attempt(fail, recording(Path(tmp)), REPEATS[0])


class GridTest(unittest.TestCase):
    def test_the_last_option_counts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            seq = replace(recording(Path(tmp)), front_end=["--grid", "50", "--grid", 40])

        self.assertEqual(grid_px(seq), 40)


class TrackCacheTest(unittest.TestCase):
    def test_another_front_end_does_not_reuse_the_tracks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            seq = recording(Path(tmp))

        self.assertNotEqual(tracks_csv(seq), tracks_csv(replace(seq, front_end=basalt_flow_args(50))))


if __name__ == "__main__":
    unittest.main()
