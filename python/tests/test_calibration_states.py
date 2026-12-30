"""Tests of reading the filter's calibration states and of judging their claimed sigma."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from msckf_gates.stage3_calibration_states import COLUMNS, Calibration, final_calibration, spread_over_claim


def with_center(x: float, sigma: float) -> Calibration:
    return Calibration(np.array([x, 0.0]), np.array([sigma, 1.0]), np.zeros(3), np.zeros(3))


class FinalCalibrationTest(unittest.TestCase):
    def test_the_last_image_counts(self) -> None:
        names = [c for columns in COLUMNS.values() for c in columns]
        with tempfile.TemporaryDirectory() as folder:
            frames = Path(folder) / "frames.csv"
            rows = [names, ["0"] * len(names), [str(i) for i in range(len(names))]]
            frames.write_text("\n".join(",".join(r) for r in rows) + "\n")

            calibration = final_calibration(frames)

        np.testing.assert_allclose(calibration.center_px, [0, 1])
        np.testing.assert_allclose(calibration.shift_cm, [7, 8, 9])


class SpreadOverClaimTest(unittest.TestCase):
    def test_recordings_further_apart_than_claimed_give_more_than_one(self) -> None:
        apart = spread_over_claim([with_center(x, 0.5) for x in (-1.0, 0.0, 1.0)])

        self.assertAlmostEqual(apart[0], 2.0)


if __name__ == "__main__":
    unittest.main()
