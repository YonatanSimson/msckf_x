"""Bookkeeping of the filter noise study."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from msckf_gates.common import GateReport
from msckf_gates.stage3_noise_study import (
    PRESENT,
    Holds,
    Result,
    check_holds,
    mean_nees,
    noise_setting,
    record_consistency,
    rejected_fraction,
    unique_jobs,
)


def result(diverged: bool, rejected: float) -> Result:
    return Result(0.1, diverged, 0.03, rejected, 1.0, 1.0, 1.0, Holds(0, 0, 0))


class NoiseStudy(unittest.TestCase):
    def test_runs_a_sequence_of_two_datasets_once(self) -> None:
        room, corridor = SimpleNamespace(name="tumvi_room1"), SimpleNamespace(name="tumvi_corridor1")

        jobs = unique_jobs([[room], [room, corridor]], [PRESENT, noise_setting(1.0, 1.0)])  # type: ignore[list-item]

        self.assertEqual(len(jobs), 4)

    def test_mean_nees_skips_images_without_ground_truth(self) -> None:
        frames = [{"nees_pos": v} for v in ("nan", "3", "9")]

        self.assertAlmostEqual(mean_nees(frames, "nees_pos", 3), 2.0)

    def test_mean_nees_is_nan_without_ground_truth(self) -> None:
        self.assertTrue(np.isnan(mean_nees([{"nees_pos": "nan"}], "nees_pos", 3)))

    def test_rejected_fraction_is_of_the_tested_features(self) -> None:
        frames = [{"rejected_chi2": "1", "used": "9"}, {"rejected_chi2": "0", "used": "10"}]

        self.assertAlmostEqual(rejected_fraction(frames), 0.05)

    def test_counts_only_the_images_held_while_moving(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            gt = Path(d) / "gt.csv"  # still for 1 s, then 1 m/s along x
            gt.write_text("\n".join(f"{k * 10_000_000},{max(0.0, 0.01 * k - 1.0)},0,0" for k in range(301)))
            frames = [{"t": t, "zero_velocity": z} for t, z in (("0.5", "1"), ("2.0", "1"), ("2.5", "0"))]

            self.assertEqual(check_holds(frames, gt), Holds(total=2, checked=2, moving=1))

    def test_consistency_leaves_out_diverged_runs(self) -> None:
        report = GateReport("test")

        record_consistency(report, "set", [result(False, 0.05), result(True, 0.95)])

        recorded = {r["name"]: r["value"] for r in report.records}
        self.assertAlmostEqual(recorded["set: features rejected, median"], 0.05)


if __name__ == "__main__":
    unittest.main()
