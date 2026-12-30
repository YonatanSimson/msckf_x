"""Tests of taking the refined camera from the logs of other recordings."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

from msckf_gates.stage3_intrinsics_study import of_the_others, option, refined_camera, variants, write_camchain


class RefinedCameraTest(unittest.TestCase):
    def test_a_line_cut_off_by_a_crash_is_passed_over(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "run.log"
            log.write_text(
                "cam0 intrinsics = 1.000,2.000,3.000,4.000 | 0.001,-0.002,0.003,0.004\ncam0 intrinsics = 9.term"
            )

            camera = refined_camera(log)

        assert camera is not None
        np.testing.assert_allclose(camera, [1, 2, 3, 4, 0.001, -0.002, 0.003, 0.004])


class OfTheOthersTest(unittest.TestCase):
    def test_a_recording_never_corrects_itself(self) -> None:
        cameras = {"a": np.array([100.0]), "b": np.array([1.0]), "c": np.array([3.0])}

        self.assertEqual(of_the_others(cameras, "a")[0], 2.0)


class OptionTest(unittest.TestCase):
    def test_the_last_one_counts(self) -> None:
        self.assertEqual(option(["x", "--tracks", "a", "--gt", "g", "--tracks", "b"], "--tracks"), "b")


class VariantsTest(unittest.TestCase):
    def test_center_only_keeps_the_rest_and_the_opposite_mirrors_the_change(self) -> None:
        published, refined = np.arange(8.0), np.arange(8.0) + 1.0

        found = variants(published, refined)

        np.testing.assert_allclose(found["center only"], [0, 1, 3, 4, 4, 5, 6, 7])
        np.testing.assert_allclose(found["opposite change"], published - 1.0)


class WriteCamchainTest(unittest.TestCase):
    def test_pose_is_inverted_and_values_keep_their_order(self) -> None:
        T_imu_cam = np.array([[0, -1, 0, 1], [1, 0, 0, 2], [0, 0, 1, 3], [0, 0, 0, 1]], dtype=float)
        sensor = {"T_BS": {"data": T_imu_cam.ravel().tolist()}, "camera_model": "pinhole", "resolution": [640, 480],
                  "distortion_model": "equidistant", "timeshift_cam_imu": -0.015}  # fmt: skip
        with tempfile.TemporaryDirectory() as folder:
            given, written = Path(folder) / "sensor.yaml", Path(folder) / "camchain.yaml"
            given.write_text(yaml.safe_dump(sensor))

            write_camchain(given, np.arange(8.0), written)
            cam0 = yaml.safe_load(written.read_text())["cam0"]

        np.testing.assert_allclose(np.array(cam0["T_cam_imu"]) @ T_imu_cam, np.eye(4), atol=1e-12)
        self.assertEqual((cam0["intrinsics"], cam0["distortion_coeffs"]), ([0, 1, 2, 3], [4, 5, 6, 7]))
        self.assertEqual(cam0["timeshift_cam_imu"], -0.015)
