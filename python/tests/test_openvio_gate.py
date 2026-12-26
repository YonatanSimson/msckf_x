"""The OpenVIO comparison gate: configs, UZH-FPV data and complete runs (no OpenVIO build needed)."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from msckf_gates import openvio_data, sequences
from msckf_gates.openvio_data import link_uzh_images, options, uzh_settings
from msckf_gates.stage3_openvio import PUBLISHED, config_of, require_complete

CAMERA = {
    "intrinsics": [408.0, 408.0, 320.0, 240.0],
    "distortion_coeffs": [0.1, 0.2, 0.3, 0.4],
    "resolution": [640, 480],
    "T_cam_imu": [[1.0, 0.0, 0.0, 0.5], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
    "timeshift_cam_imu": -0.016,
}
FLIGHT = "indoor_45_2_snapdragon_with_gt"


class OpenVioConfigs(unittest.TestCase):
    def test_published_means_are_those_of_the_release_notes(self) -> None:
        euroc = [ate for name, ate in PUBLISHED.items() if name.startswith("euroc_")]

        self.assertEqual(len(euroc), 11)
        self.assertAlmostEqual(sum(euroc) / 11, 0.122, places=3)

    def test_every_published_sequence_is_in_our_benchmark(self) -> None:
        names = {s.name for s in [*sequences.euroc(Path("/d")), *sequences.tumvi(Path("/d"))]}

        self.assertLessEqual(set(PUBLISHED), names)

    def test_euroc_runs_with_its_shipped_config(self) -> None:
        config, settings = config_of(sequences.euroc(Path("/d"))[0])

        self.assertEqual((config.name, settings), ("euroc.yaml", {}))

    def test_options_are_command_line_overrides(self) -> None:
        self.assertEqual(options({"camera.params": [1.0, 2.0]}), ["--camera.params=[1.0, 2.0]"])


class UzhFpv(unittest.TestCase):
    def setUp(self) -> None:
        calibration = patch.object(openvio_data, "uzh_calibration", return_value=CAMERA)
        calibration.start()
        self.addCleanup(calibration.stop)

    def test_pixel_settings_scale_with_the_focal_length(self) -> None:
        settings = uzh_settings(sequences.uzh_fpv([Path("/d") / FLIGHT])[0])

        self.assertEqual(settings["initializer.max_still_disparity"], 20.0)
        self.assertEqual(settings["landmark_tracker.search_radius"], 10.0)

    def test_extrinsics_map_the_camera_to_the_imu(self) -> None:
        settings = uzh_settings(sequences.uzh_fpv([Path("/d") / FLIGHT])[0])

        self.assertEqual(settings["rig.imu_from_camera"][0][3], -0.5)  # type: ignore[index]

    def test_images_are_linked_by_their_time_on_the_imu_clock(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / FLIGHT / "mav0" / "cam0"
            (source / "data").mkdir(parents=True)
            (source / "data" / "image_0_0.png").touch()
            (source / "data.csv").write_text("#timestamp [ns],filename\n1000000000,image_0_0.png\n")
            cam = Path(tmp) / "prepared"

            link_uzh_images(sequences.uzh_fpv([Path(tmp) / FLIGHT])[0], cam)

            self.assertTrue((cam / "data" / "984000000.png").exists())
            self.assertIn("984000000,984000000.png", (cam / "data.csv").read_text())


class CompleteRuns(unittest.TestCase):
    def check(self, poses: int) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "run.log").write_text("Run summary: initialized_image=4 images_with_state=3 candidates=1\n")
            (Path(tmp) / "est.txt").write_text("0 0 0 0 0 0 0 1\n" * poses)
            require_complete(Path(tmp))

    def test_one_pose_per_image_with_a_state_is_complete(self) -> None:
        self.check(poses=3)

    def test_truncated_trajectory_is_refused(self) -> None:
        with self.assertRaises(RuntimeError):
            self.check(poses=2)

    def test_run_without_a_summary_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(RuntimeError):
            require_complete(Path(tmp))


if __name__ == "__main__":
    unittest.main()
