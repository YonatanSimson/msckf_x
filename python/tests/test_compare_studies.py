"""Reading and comparing study runs."""

import tempfile
import unittest
from pathlib import Path

from compare_studies import Outcome, changed, dataset_of, load_outcome

FRAMES = """t,used,zero_velocity,tilt_err_deg,nees_pos
0,0,1,9,nan
1,5,0,0.5,3
2,5,0,0.7,9
9,5,0,4,6
"""


class CompareStudies(unittest.TestCase):
    def test_start_tilt_is_of_the_seconds_after_the_first_update(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "eval").mkdir()
            (Path(d) / "eval" / "metrics.csv").write_text("ate_rmse_m\n0.2\n")
            (Path(d) / "frames.csv").write_text(FRAMES)

            self.assertEqual(load_outcome(Path(d)), Outcome(0.2, 1, 0.7, 2.0))

    def test_reports_a_run_whose_error_changed(self) -> None:
        self.assertTrue(changed(Outcome(0.20, 0, 0.1, 1.0), Outcome(0.21, 0, 0.1, 1.0)))
        self.assertFalse(changed(Outcome(0.20, 0, 0.1, 1.0), Outcome(0.201, 0, 0.2, 1.0)))

    def test_tells_the_lamaria_cameras_apart(self) -> None:
        self.assertEqual(dataset_of("lamaria_fisheye_R_01_easy"), "lamaria_fisheye")
        self.assertEqual(dataset_of("lamaria_R_01_easy"), "lamaria")


if __name__ == "__main__":
    unittest.main()
