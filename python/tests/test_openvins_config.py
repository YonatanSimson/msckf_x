"""Tests of changing a copy of an OpenVINS config."""

import tempfile
import unittest
from pathlib import Path

from msckf_gates.openvins_config import option, scale_imu_noise, set_options

NOISE = """imu0:
  accelerometer_noise_density: 2.0e-3  # [ m / s^2 ]
  accelerometer_random_walk: 3.0e-3
  gyroscope_noise_density: 1.0e-4
  gyroscope_random_walk: 2.0e-5
  update_rate: 200.0
"""


class OpenvinsConfigTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        (self.folder / "estimator_config.yaml").write_text("num_pts: 200 # features\nnum_pts_extra: 3\n")
        (self.folder / "kalibr_imu_chain.yaml").write_text(NOISE)

    def test_an_option_is_set_and_read_back(self) -> None:
        set_options(self.folder, {"num_pts": "190"})

        self.assertEqual(option(self.folder, "num_pts"), "190")
        self.assertEqual(option(self.folder, "num_pts_extra"), "3")

    def test_an_unknown_option_is_refused(self) -> None:
        with self.assertRaises(RuntimeError):
            set_options(self.folder, {"num_points": "190"})

    def test_all_noise_is_scaled_and_nothing_else(self) -> None:
        scale_imu_noise(self.folder, 2.0)

        text = (self.folder / "kalibr_imu_chain.yaml").read_text()
        self.assertIn("accelerometer_noise_density: 0.004 ", text)
        self.assertIn("gyroscope_random_walk: 4e-05", text)
        self.assertIn("update_rate: 200.0", text)


if __name__ == "__main__":
    unittest.main()
