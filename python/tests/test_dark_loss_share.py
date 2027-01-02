"""The share of lost points, averaged as in the tracker."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from dark_loss_share import SMOOTH_IMAGES, loss_shares, smoothed


class DarkLossShare(unittest.TestCase):
    def test_counts_every_reason_and_survives_an_image_without_points(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            frames = Path(folder) / "frames.csv"
            frames.write_text("tracked,lost_klt,rejected_fb,rejected_ransac\n0,0,0,0\n6,1,2,1\n")

            np.testing.assert_allclose(loss_shares(frames), [np.nan, 0.4])

    def test_the_average_passes_over_images_without_points(self) -> None:
        np.testing.assert_allclose(smoothed(np.array([np.nan, 0.8, np.nan, 0.6])), [0.0, 0.8, 0.8, 0.7])

    def test_the_average_forgets(self) -> None:
        shares = smoothed(np.concatenate([np.ones(100), np.zeros(5 * SMOOTH_IMAGES)]))

        self.assertEqual(shares[99], 1.0)
        self.assertLess(shares[-1], 0.01)


if __name__ == "__main__":
    unittest.main()
