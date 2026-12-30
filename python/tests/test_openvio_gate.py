"""The OpenVIO comparison gate: configs, UZH-FPV data and complete runs (no OpenVIO build needed)."""

import argparse
import itertools
import math
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock, patch

from msckf_gates import openvio_data, openvio_runs, sequences, stage3_openvio
from msckf_gates.common import GateReport
from msckf_gates.comparison import Scores
from msckf_gates.openvio_data import link_images, options, uzh_settings
from msckf_gates.openvio_runs import (
    Run,
    config_of,
    paper_variants,
    prepared,
    require_complete,
    require_same_origin,
    run_and_score,
)
from msckf_gates.stage3_baselines import config_of as baseline_config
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

            link_images(sequences.uzh_fpv([Path(tmp) / FLIGHT])[0], cam, -16_000_000)

            self.assertTrue((cam / "data" / "984000000.png").exists())
            self.assertIn("984000000,984000000.png", (cam / "data.csv").read_text())


class LamariaImages(unittest.TestCase):
    def test_names_sort_by_time_when_the_times_gain_a_digit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "R_07_medium" / "mav0" / "cam0"
            (source / "data").mkdir(parents=True)
            (source / "data.csv").write_text("#timestamp [ns],filename\n999,999.png\n1049,1049.png\n")
            cam = Path(tmp) / "prepared"

            link_images(sequences.lamaria_rectified([Path(tmp) / "R_07_medium"])[0], cam, 0)

            self.assertEqual(sorted(p.name for p in (cam / "data").iterdir()), ["0999.png", "1049.png"])

    def test_rectified_recordings_have_a_baseline_config(self) -> None:
        self.assertEqual(baseline_config(sequences.lamaria_rectified([Path("/d/R_01_easy")])[0])[0], "lamaria")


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
        self.patched(openvio_runs, "git_version", "v1")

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

    def finished_run(self) -> Run:
        """A run of a whose OpenVIO wrote one pose for one image, ready to be reused."""
        r = Run(self.sequence("a"), self.tmp / "out")
        self.patched(openvio_runs, "image_times", [0.0])
        self.patched(openvio_runs, "score", Scores(0.1, 0.1, 90.0))
        self.script.side_effect = self.openvio_writes_one_pose
        self.assertIsInstance(run_and_score(r, reuse=False), Scores)
        self.script.reset_mock()
        return r

    def openvio_writes_one_pose(self, cmd: list[str], log: Path) -> str:
        if "odometry" in cmd:
            log.write_text("images_with_state=1\n")
            (log.parent / "est.txt").write_text("0.5 0 0 0 0 0 0 1\n")
        return ""

    def test_finished_run_is_only_scored_with_reuse(self) -> None:
        r = self.finished_run()

        self.assertIsInstance(run_and_score(r, reuse=True), Scores)
        self.script.assert_not_called()

    def test_run_of_another_build_or_config_is_refused(self) -> None:
        for file in ("build/bin/vio", "config/euroc.yaml"):
            with self.subTest(file):
                r = self.finished_run()
                (self.tmp / file).write_text(f"changed {file}")

                self.assertIn("run without --reuse", str(run_and_score(r, reuse=True)))

    def test_run_of_another_commit_is_refused(self) -> None:
        r = self.finished_run()
        self.patched(openvio_runs, "git_version", "v2")

        self.assertIn("run without --reuse", str(run_and_score(r, reuse=True)))

    def test_killed_run_is_made_again_with_reuse(self) -> None:
        r = self.finished_run()
        (r.dir / openvio_runs.MADE_FROM).unlink()

        self.assertIsInstance(run_and_score(r, reuse=True), Scores)
        self.script.assert_called_once()

    def test_failed_rerun_leaves_no_older_result(self) -> None:
        r = self.finished_run()
        (r.dir / "eval").mkdir()
        self.script.side_effect = RuntimeError("killed")

        self.assertIn("killed", str(run_and_score(r, reuse=False)))
        self.assertFalse((r.dir / "eval").exists() or (r.dir / "est.txt").exists())

    def test_missing_dataset_is_a_failed_run(self) -> None:
        result = run_and_score(Run(self.sequence("missing"), self.tmp / "out"), reuse=False)

        self.assertIn("FileNotFoundError", str(result))


class PaperMedians(unittest.TestCase):
    ARGS = argparse.Namespace(workers=1, reuse=False, out="x", set=[], only="room1", paper_runs=True)

    def test_unchanged_run_counts_and_is_not_made_again(self) -> None:
        seq = sequences.tumvi(Path("/d"), ["room1"])[0]
        with patch.object(stage3_openvio, "paper_variants", return_value=[("a",), ("b",)]):
            runs = stage3_openvio.paper_runs([seq], self.ARGS)
        with patch.object(stage3_openvio, "run_and_score", return_value=Scores(0.1, 0.1, 90.0)) as made:
            stage3_openvio.paper_medians(MagicMock(), runs, self.ARGS)

        self.assertEqual([r.overrides for r in runs], [(), ("a",), ("b",)])
        self.assertEqual([call.args[1] for call in made.call_args_list], [True, False, False])

    def test_median_far_from_the_paper_fails_the_gate(self) -> None:
        seq, report = sequences.tumvi(Path("/d"), ["room1"])[0], GateReport("test")
        with (
            patch.object(stage3_openvio, "paper_variants", return_value=[("a",), ("b",)]),
            patch.object(stage3_openvio, "run_and_score", return_value=Scores(0.5, 0.5, 90.0)),
        ):
            stage3_openvio.run_all(report, [seq], self.ARGS)

        self.assertEqual([c.name for c in report.checks if not c.passed], ["documented ATEs not reproduced"])

    def test_failed_common_span_leaves_the_other_sequences(self) -> None:
        seqs = sequences.tumvi(Path("/d"), ["room1", "room2"])
        systems = [stage3_openvio.System("OpenVIO", Path("/o"))]
        with patch.object(stage3_openvio, "common_span_row", side_effect=[ValueError("bad stamp"), [0.1]]):
            table = stage3_openvio.common_span(MagicMock(), seqs, systems)

        self.assertTrue(math.isnan(table.rows[0][0]))
        self.assertEqual(table.rows[1], [0.1])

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
