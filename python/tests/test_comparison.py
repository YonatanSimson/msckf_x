"""Scoring shared by the comparisons with other systems: tolerance, lost runs, ratios and the common time span."""

import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from msckf_gates import comparison, sequences
from msckf_gates.common import GateReport
from msckf_gates.comparison import (
    Scores,
    System,
    ate_of,
    cell,
    check_reproduction,
    check_scored,
    clear_run,
    common_span_ates,
    common_span_row,
    geometric_mean_ratio,
    reproduced,
    stamped_poses,
)


class AteScores(unittest.TestCase):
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


class Reproduction(unittest.TestCase):
    ROOM6 = {"tumvi_room6": Scores(0.021, 0.021, 60.0)}

    def verdict(self, scores: dict[str, Scores], published: dict[str, float]) -> bool:
        report = GateReport("test")
        check_scored(report, scores, list(published))
        check_reproduction(report, {n: s.se3_m for n, s in scores.items()}, published)
        return report.passed

    def test_passes_when_every_selected_sequence_is_reproduced(self) -> None:
        self.assertTrue(self.verdict(self.ROOM6, {"tumvi_room6": 0.021}))

    def test_fails_when_nothing_matches(self) -> None:
        self.assertFalse(self.verdict({}, {}))

    def test_fails_when_a_documented_sequence_is_missing(self) -> None:
        self.assertFalse(self.verdict(self.ROOM6, {"tumvi_room6": 0.021, "tumvi_room5": 0.185}))

    def test_fails_when_an_ate_differs(self) -> None:
        self.assertFalse(self.verdict({"tumvi_room6": Scores(0.05, 0.05, 60.0)}, {"tumvi_room6": 0.021}))


class CommonSpan(unittest.TestCase):
    def test_trajectories_are_cut_to_the_time_all_of_them_cover(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.object(comparison, "evaluate") as evaluate:
            evaluate.return_value = {"ate_rmse_m": "0.1", "length_m": "50"}
            early, late = Path(tmp) / "early.txt", Path(tmp) / "late.txt"
            early.write_text("# t x\n" + "".join(f"{t} 0\n" for t in range(0, 8)))
            late.write_text("".join(f"{t} 0\n" for t in range(3, 12)))

            common_span_ates([early, late], Path("gt.csv"), Path(tmp) / "span")
            spans = [[t for t, _ in stamped_poses(Path(tmp) / "span" / i / "est.txt")] for i in "01"]

        self.assertEqual(spans, [[3, 4, 5, 6, 7]] * 2)

    def test_metrics_without_their_trajectory_do_not_count(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            seq = sequences.euroc(Path("/d"))[0]
            (Path(tmp) / seq.name / "eval").mkdir(parents=True)
            (Path(tmp) / seq.name / "eval" / "metrics.csv").write_text("error,ate_rmse_m,length_m\n,0.1,90\n")

            row = common_span_row([System("other", Path(tmp))], seq, Path(tmp) / "span")

        self.assertTrue(math.isnan(row[0]))

    def test_metrics_file_cut_short_counts_as_no_result(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "metrics.csv").touch()

            self.assertTrue(math.isnan(comparison.ate_of(Path(tmp) / "metrics.csv")))

    def test_empty_trajectory_is_an_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(RuntimeError):
            (Path(tmp) / "est.txt").touch()
            common_span_ates([Path(tmp) / "est.txt"], Path("gt.csv"), Path(tmp) / "span")

    def test_clearing_a_run_removes_its_scores(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "eval").mkdir()
            (Path(tmp) / "est.txt").touch()

            clear_run(Path(tmp), ["est.txt"])

            self.assertEqual(list(Path(tmp).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
