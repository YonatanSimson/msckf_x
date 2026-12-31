"""Tests of what the motion plot shows: which run, and where the cart stands still."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from msckf_gates import plot_sim_motion as plot


class PlotSimMotionTest(unittest.TestCase):
    def test_median_run_goes_by_the_final_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            part = Path(tmp) / "from_1"
            part.mkdir()
            (part / "epochs.csv").write_text("run,pos_err_m\n1,0.0\n1,0.9\n2,5.0\n2,0.3\n3,0.0\n3,0.1\n")

            self.assertEqual(plot.median_run(Path(tmp)), 2)

    def test_a_folder_without_runs_is_an_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                plot.median_run(Path(tmp))

    def test_a_stop_is_found(self) -> None:
        t = np.arange(0.0, 6.0, 0.1)
        x = np.clip(t, 0.0, 2.0) + np.clip(t - 4.0, 0.0, None)

        found = plot.stops({"t": t, "x": x, "y": 0.0 * t, "z": 0.0 * t})

        self.assertEqual(len(found), 1)
        np.testing.assert_allclose(found[0], (2.1, 3.9), atol=0.11)


if __name__ == "__main__":
    unittest.main()
