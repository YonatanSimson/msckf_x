"""Aria's factory IMU model applied to raw samples."""

import unittest

import numpy as np

from lamaria_rectify_imu import SensorModel, rectified_samples


class RectifiedSamples(unittest.TestCase):
    def test_the_real_values_come_back_from_raw_ones(self) -> None:
        gyro = SensorModel(np.array([[1.01, 0.002, 0.0], [-0.002, 0.99, 0.003], [0.0, 0.0, 1.0]]), np.full(3, 0.004))
        acc = SensorModel(np.diag([1.0, 0.998, 1.002]), np.array([0.25, 0.21, 0.39]))
        real = np.array([[0.1, -0.2, 0.3, 1.0, -9.0, 2.0], [0.0, 0.5, -0.4, 0.1, 0.2, 9.8]])
        raw = np.column_stack([[1e18, 2e18], (gyro.rectification @ real[:, :3].T).T + gyro.bias,
                               (acc.rectification @ real[:, 3:].T).T + acc.bias])  # fmt: skip

        samples = rectified_samples(raw, gyro, acc)

        np.testing.assert_allclose(samples[:, 1:], real, atol=1e-12)
        np.testing.assert_array_equal(samples[:, 0], raw[:, 0])


if __name__ == "__main__":
    unittest.main()
