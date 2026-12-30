"""The visloc comparison gate: recipes and complete runs (no visloc build needed)."""

import dataclasses
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from msckf_gates import sequences, stage3_visloc
from msckf_gates.stage3_visloc import (
    PUBLISHED,
    UZH_SUFFIX,
    recipe_of,
    require_complete,
    run_visloc,
    write_config,
    write_lamaria_calibration,
)


class VislocRecipes(unittest.TestCase):
    def test_every_documented_sequence_is_in_our_benchmark(self) -> None:
        root = Path("/data")
        flights = [root / f"{n}{UZH_SUFFIX}" for n in sequences.UZH_FPV]

        names = {s.name for s in [*sequences.euroc(root), *sequences.tumvi(root), *sequences.uzh_fpv(flights)]}

        self.assertLessEqual(set(PUBLISHED), names)

    def test_uzh_fpv_holds_still_and_reads_the_converted_flight(self) -> None:
        seq = sequences.uzh_fpv([Path("/data/indoor_45_2_snapdragon_with_gt")])[0]

        recipe = recipe_of(seq)

        self.assertEqual(recipe.flags, ("--static-hold",))
        self.assertEqual(recipe.calibration, recipe.dataset / "calibration.json")

    def test_the_raw_fisheye_has_no_recipe(self) -> None:
        with self.assertRaises(ValueError):
            recipe_of(sequences.lamaria_fisheye([Path("/data/R_01_easy")])[0])

    def test_lamaria_calibration_has_the_recordings_own_cameras(self) -> None:
        pose = {"qvec": [0.1, 0.2, 0.3, 0.9], "tvec": [1.0, 2.0, 3.0]}
        camera = {"params": [241.0, 242.0, 380.0, 285.0], "resolution": {"width": 758, "height": 572}, "T_b_s": pose}
        ours = {"value0": {"T_imu_cam": [{}, {}], "resolution": [[], []], "accel_noise_std": [0.016],
                           "intrinsics": [{"intrinsics": {"xi": 0.0, "alpha": 0.0}} for _ in range(2)]}}  # fmt: skip
        with tempfile.TemporaryDirectory() as tmp:
            root, seq = Path(tmp), sequences.converted("lamaria", [Path(tmp) / "R_02_easy"])[0]
            (root / "R_01_easy_calib_variantA_default_noise.json").write_text(json.dumps(ours))
            calibrations = root / "R_02_easy" / "pinhole_calibrations"
            calibrations.mkdir(parents=True)
            (calibrations / "R_02_easy.json").write_text(json.dumps({"cam0": camera, "cam1": camera}))
            with (patch.object(stage3_visloc, "LAMARIA_CONFIGS", root),
                  patch.object(stage3_visloc, "data_dir", return_value=root)):  # fmt: skip
                write_lamaria_calibration(seq)
                written = json.loads(recipe_of(seq).calibration.read_text())["value0"]

        self.assertEqual(written["intrinsics"][0]["intrinsics"]["fy"], 242.0)
        self.assertEqual(written["T_imu_cam"][0]["qw"], 0.9)
        self.assertEqual(written["accel_noise_std"], [0.016])

    def test_config_keeps_the_file_and_adds_the_static_start(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base.json"
            base.write_text(json.dumps({"value0": {"config.vio_max_states": 3}}))
            euroc = recipe_of(sequences.euroc(Path("/data"))[0])
            recipe = dataclasses.replace(euroc, config=base)

            write_config(recipe, Path(tmp) / "out.json")
            written = json.loads((Path(tmp) / "out.json").read_text())

        self.assertEqual(written["value0"], {"config.vio_max_states": 3, "config.vio_init_accel_average_s": 0.5})


class VislocRunCompleteness(unittest.TestCase):
    def check(self, poses: int) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "summary.txt").write_text("sensor_only=true\nframes_processed=3\n")
            (Path(tmp) / "trajectory.tum").write_text("0 0 0 0 0 0 0 1\n" * poses)
            require_complete(Path(tmp))

    def test_one_pose_per_frame_is_complete(self) -> None:
        self.check(poses=3)

    def test_truncated_trajectory_is_refused(self) -> None:
        with self.assertRaises(RuntimeError):
            self.check(poses=2)

    def test_run_without_a_summary_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(RuntimeError):
            require_complete(Path(tmp))

    def test_failed_conversion_leaves_no_older_result(self) -> None:
        seq = sequences.uzh_fpv([Path("/data/indoor_45_2_snapdragon_with_gt")])[0]
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / seq.name / "eval").mkdir(parents=True)
            with patch.object(stage3_visloc, "convert_uzh", side_effect=RuntimeError), self.assertRaises(RuntimeError):
                run_visloc(seq, Path(tmp), 1)

            self.assertEqual(list((Path(tmp) / seq.name).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
