"""The visloc comparison gate: recipes, reproduction tolerance and ratios (no visloc build needed)."""

import dataclasses
import json
import math
import tempfile
import unittest
from pathlib import Path

from msckf_gates import sequences
from msckf_gates.common import GateReport
from msckf_gates.stage3_visloc import (
    PUBLISHED,
    UZH_SUFFIX,
    Scores,
    ate_of,
    cell,
    check_reproduction,
    geometric_mean_ratio,
    recipe_of,
    reproduced,
    require_complete,
    write_config,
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

    def test_lamaria_has_no_recipe(self) -> None:
        with self.assertRaises(ValueError):
            recipe_of(sequences.converted("lamaria", [Path("/data/R_01_easy")])[0])

    def test_config_keeps_the_file_and_adds_the_static_start(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base.json"
            base.write_text(json.dumps({"value0": {"config.vio_max_states": 3}}))
            euroc = recipe_of(sequences.euroc(Path("/data"))[0])
            recipe = dataclasses.replace(euroc, config=base)

            write_config(recipe, Path(tmp) / "out.json")
            written = json.loads((Path(tmp) / "out.json").read_text())

        self.assertEqual(written["value0"], {"config.vio_max_states": 3, "config.vio_init_accel_average_s": 0.5})


class VislocScores(unittest.TestCase):
    def test_small_ate_may_differ_by_a_centimetre(self) -> None:
        self.assertTrue(reproduced(0.030, 0.021))
        self.assertFalse(reproduced(0.032, 0.021))

    def test_large_ate_may_differ_by_ten_percent(self) -> None:
        self.assertTrue(reproduced(0.70, 0.65))
        self.assertFalse(reproduced(0.72, 0.65))

    def test_nan_is_not_a_reproduction(self) -> None:
        self.assertFalse(reproduced(math.nan, 0.05))

    def test_error_above_a_tenth_of_the_path_is_lost(self) -> None:
        self.assertTrue(Scores(9.0, 10.1, 100.0).lost)
        self.assertFalse(Scores(9.0, 9.9, 100.0).lost)

    def test_ratio_skips_sequences_either_system_lacks(self) -> None:
        ratio, count = geometric_mean_ratio([[2.0, 1.0], [8.0, 1.0], [math.nan, 1.0], [1.0, math.inf]], 0, 1)

        self.assertAlmostEqual(ratio, 4.0)
        self.assertEqual(count, 2)

    def test_absent_run_has_no_ate(self) -> None:
        self.assertTrue(math.isnan(ate_of(Path("/nonexistent/metrics.csv"))))

    def test_lost_run_is_named_in_the_table(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            metrics = Path(tmp) / "metrics.csv"
            metrics.write_text("error,ate_rmse_m,length_m\n,12174.9,90.5\n")

            self.assertEqual(cell(ate_of(metrics)), "lost")


class VislocGate(unittest.TestCase):
    ROOM6 = {"tumvi_room6": Scores(0.021, 0.021, 60.0)}

    def verdict(self, scores: dict[str, Scores], only: str) -> bool:
        report = GateReport("test")
        check_reproduction(report, scores, only)
        return report.passed

    def test_passes_when_every_selected_sequence_is_reproduced(self) -> None:
        self.assertTrue(self.verdict(self.ROOM6, "tumvi_room6"))

    def test_fails_when_nothing_matches(self) -> None:
        self.assertFalse(self.verdict({}, "nothing"))

    def test_fails_when_a_documented_sequence_is_missing(self) -> None:
        self.assertFalse(self.verdict(self.ROOM6, "tumvi"))

    def test_fails_when_an_ate_differs(self) -> None:
        self.assertFalse(self.verdict({"tumvi_room6": Scores(0.05, 0.05, 60.0)}, "tumvi_room6"))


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


if __name__ == "__main__":
    unittest.main()
