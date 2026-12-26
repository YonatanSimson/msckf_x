"""Per-dataset IMU noise: which options each dataset's runs get, and the tools that set or check it."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

from imu_rest_noise import density
from msckf_gates import sequences
from msckf_gates.stage3_uzh_study import Variant, write_imu_yaml


class DatasetNoise(unittest.TestCase):
    def test_uzh_fpv_uses_our_noise_not_inflated(self) -> None:
        seq = sequences.uzh_fpv([Path("/data/flight")])[0]

        self.assertEqual(seq.imu_yaml, sequences.UZH_FPV_IMU)
        self.assertEqual(seq.noise, ("--imu-noise-scale", "1", "--pixel-sigma", "2"))

    def test_other_datasets_keep_the_inflated_noise(self) -> None:
        seqs = [*sequences.euroc(Path("/data")), *sequences.converted("lamaria", [Path("/data/R_01")])]

        self.assertEqual({s.noise for s in seqs}, {("--imu-noise-scale", "4", "--pixel-sigma", "2")})

    def test_study_yaml_replaces_only_the_densities(self) -> None:
        seq = sequences.uzh_fpv([Path("/data/flight")])[0]
        expected = yaml.safe_load(sequences.UZH_FPV_IMU.read_text())
        expected.update(gyroscope_noise_density=1.0, accelerometer_noise_density=2.0)

        with tempfile.TemporaryDirectory() as d:
            write_imu_yaml(seq, Variant("x", (1.0, 2.0)), Path(d) / "imu.yaml")
            written = yaml.safe_load((Path(d) / "imu.yaml").read_text())

        self.assertEqual(written, expected)

    def test_density_recovers_the_noise_of_white_samples(self) -> None:
        dt = 0.002
        samples = np.random.default_rng(1).normal(0.0, 0.01 / np.sqrt(dt), (20000, 3))

        self.assertAlmostEqual(density(samples, dt), 0.01, delta=2e-4)


if __name__ == "__main__":
    unittest.main()
