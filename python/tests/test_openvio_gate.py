"""The OpenVIO comparison gate: configs, UZH-FPV data and complete runs (no OpenVIO build needed)."""

import argparse
import itertools
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock, patch

from msckf_gates import openvio_data, openvio_runs, sequences, stage3_openvio
from msckf_gates.comparison import Scores
from msckf_gates.openvio_data import link_uzh_images, options, uzh_settings
from msckf_gates.openvio_runs import Run, config_of, paper_variants, prepared, require_complete, require_same_origin
from msckf_gates.stage3_openvio import PUBLISHED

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


class PaperRuns(unittest.TestCase):
    def variants(self, name: str) -> list[tuple[str, ...]]:
        with tempfile.TemporaryDirectory() as tmp, patch.object(openvio_runs, "openvio_dir", return_value=Path(tmp)):
            (Path(tmp) / "config").mkdir()
            (Path(tmp) / "config" / "tum_vi.yaml").write_text("imu:\n  gyro_noise: 0.0002  # x\n  accel_noise: 0.003\n")
            return paper_variants(sequences.tumvi(Path("/d"), [name])[0])

    def test_rooms_have_five_runs_and_long_sequences_three(self) -> None:
        self.assertEqual((len(self.variants("room1")), len(self.variants("slides1"))), (4, 2))

    def test_noise_is_scaled_by_a_tenth(self) -> None:
        self.assertEqual(self.variants("slides1")[0], ("imu.gyro_noise=0.00018", "imu.accel_noise=0.0027"))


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
    def check(self, poses: int, images: int = 4) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "run.log").write_text("Run summary: initialized_image=4 images_with_state=3 candidates=1\n")
            (Path(tmp) / "est.txt").write_text("0 0 0 0 0 0 0 1\n" * poses)
            require_complete(Path(tmp), images)

    def test_one_pose_per_image_with_a_state_is_complete(self) -> None:
        self.check(poses=3)

    def test_truncated_trajectory_is_refused(self) -> None:
        with self.assertRaises(RuntimeError):
            self.check(poses=2)

    def test_run_without_a_summary_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(RuntimeError):
            (Path(tmp) / "run.log").write_text("killed\n")
            require_complete(Path(tmp), 4)

    def test_run_covering_less_than_half_the_images_is_refused(self) -> None:
        with self.assertRaises(RuntimeError):
            self.check(poses=3, images=7)


class PreparedData(unittest.TestCase):
    """Two copies, a and b, of one sequence; OpenVIO's script and binary are stand-ins."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        for root, sensor in itertools.product("ab", ("cam0", "imu0")):
            folder = self.tmp / root / "MH_01_easy" / "mav0" / sensor
            folder.mkdir(parents=True)
            (folder / "data.csv").touch()
        for file in ("build/bin/vio", "config/euroc.yaml"):
            (self.tmp / file).parent.mkdir(parents=True)
            (self.tmp / file).touch()
        self.script = self.patched(openvio_runs, "run", "")
        self.patched(openvio_data, "data_dir", self.tmp)
        self.patched(openvio_runs, "openvio_dir", self.tmp)

    def patched(self, module: ModuleType, name: str, value: object) -> MagicMock:
        patcher = patch.object(module, name, return_value=value)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def sequence(self, root: str) -> sequences.Sequence:
        return sequences.euroc(self.tmp / root, ["MH_01_easy"])[0]

    def prepare(self, root: str) -> Path:
        with prepared(self.sequence(root), self.tmp / "log"):
            return (openvio_data.prepared_dir(self.sequence(root)) / "imu0").resolve()

    def source(self, root: str) -> Path:
        return (self.tmp / root / "MH_01_easy" / "mav0" / "imu0").resolve()

    def test_is_rebuilt_only_when_the_source_moves(self) -> None:
        linked = [self.prepare(root) for root in "aab"]

        self.assertEqual(linked, [self.source(root) for root in "aab"])
        self.assertEqual(self.script.call_count, 2)

    def test_failed_rebuild_does_not_pass_for_the_earlier_source(self) -> None:
        self.prepare("a")
        self.script.side_effect = [RuntimeError("killed"), ""]
        with self.assertRaises(RuntimeError):
            self.prepare("b")

        self.assertEqual(self.prepare("a"), self.source("a"))

    def test_missing_dataset_leaves_the_prepared_files(self) -> None:
        self.prepare("a")

        with self.assertRaises(FileNotFoundError):
            self.prepare("missing")

        self.assertTrue((openvio_data.prepared_dir(self.sequence("a")) / "imu0").is_symlink())

    def test_is_not_rebuilt_while_a_run_reads_it(self) -> None:
        with ThreadPoolExecutor(max_workers=1) as ex:
            with prepared(self.sequence("a"), self.tmp / "log"):
                other = ex.submit(self.prepare, "b")
                with self.assertRaises(TimeoutError):
                    other.result(timeout=0.2)

            self.assertEqual(other.result(timeout=5), self.source("b"))

    def reuse(self, r: Run) -> None:
        made = Run(self.sequence("a"), self.tmp / "out")
        made.dir.mkdir(parents=True, exist_ok=True)
        (made.dir / openvio_runs.MADE_FROM).write_text(openvio_runs.made_from(made))
        require_same_origin(r)

    def test_trajectory_made_the_same_way_is_reused(self) -> None:
        self.reuse(Run(self.sequence("a"), self.tmp / "out"))

    def test_trajectory_of_other_options_is_not_reused(self) -> None:
        with self.assertRaises(RuntimeError):
            self.reuse(Run(self.sequence("a"), self.tmp / "out", ("estimator.max_landmarks=0",)))

    def test_trajectory_of_other_data_is_not_reused(self) -> None:
        with self.assertRaises(RuntimeError):
            self.reuse(Run(self.sequence("b"), self.tmp / "out"))


class PaperMedians(unittest.TestCase):
    def test_failed_run_is_noted_and_counts_as_infinite(self) -> None:
        seq, report = sequences.euroc(Path("/d"), ["MH_01_easy"])[0], MagicMock()
        runs = [Run(seq, Path("/o"), (str(k),)) for k in range(3)]
        results = [Scores(0.1, 0.1, 90.0), "killed", Scores(0.3, 0.3, 90.0)]
        with patch.object(stage3_openvio, "run_and_score", side_effect=results):
            medians = stage3_openvio.paper_medians(report, runs, argparse.Namespace(workers=1, reuse=False))

        self.assertEqual(medians, {seq.name: 0.3})
        self.assertIn("killed", report.note.call_args.args[0])


if __name__ == "__main__":
    unittest.main()
