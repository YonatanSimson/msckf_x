"""Tests of the drift per stretch and of its grouping by condition."""

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from msckf_gates.conditions import FilterLog, Stretch, stretches, survival
from msckf_gates.stage3_conditions import CONDITIONS, condition_table
from start_metrics import Poses


def circling(turn_dps: float) -> Poses:
    """20 s at 1 m/s along a line, turning about the vertical."""
    t = np.arange(0.0, 20.0, 0.05)
    p = np.column_stack([t, np.zeros_like(t), np.zeros_like(t)])
    return Poses(t, p, Rotation.from_euler("z", turn_dps * t[:, None], degrees=True))


class StretchesTest(unittest.TestCase):
    def test_conditions_are_those_of_the_ground_truth(self) -> None:
        truth = circling(30.0)

        found = stretches(truth, truth, 5.0)

        self.assertEqual([s.cell for s in found], [0, 1, 2, 3])
        self.assertAlmostEqual(found[0].turn_dps, 30.0, places=6)
        self.assertAlmostEqual(found[0].speed_mps, 1.0, places=6)

    def test_drift_counts_only_where_it_happens(self) -> None:
        truth = circling(30.0)
        yaw_error = np.clip(truth.t - 5.0, 0.0, 4.0)
        est = Poses(truth.t, truth.p, Rotation.from_euler("z", yaw_error[:, None], degrees=True) * truth.R)

        found = [s.yaw_deg for s in stretches(est, truth, 5.0)]

        np.testing.assert_allclose(found, [0.0, 4.0, 0.0, 0.0], atol=0.06)

    def test_a_heading_wrong_from_the_start_is_no_position_drift(self) -> None:
        truth, turn = circling(0.0), Rotation.from_euler("z", 90, degrees=True)

        found = stretches(Poses(truth.t, turn.apply(truth.p), turn * truth.R), truth, 5.0)

        self.assertAlmostEqual(max(s.position_m for s in found), 0.0, places=6)


class FilterLogTest(unittest.TestCase):
    def test_the_claimed_drift_is_the_growth_of_the_variance(self) -> None:
        log = FilterLog(np.array([5.0, 7.0, 9.0, 11.0]), np.array([3.0, 4.0, 5.0, 9.0]))

        self.assertAlmostEqual(log.claimed_yaw_deg(1, 5.0), 4.0)


class SurvivalTest(unittest.TestCase):
    def test_share_of_the_features_seen_again(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            tracks = Path(folder) / "tracks.csv"
            rows = ["0,1", "0,2", "0,3", "0,4", "1000000000,1", "1000000000,9", "2000000000,1", "2000000000,9"]
            tracks.write_text("frame,t_ns,track,u,v\n" + "".join(f"7,{row},0,0\n" for row in rows))

            found = survival(tracks)

        np.testing.assert_allclose(found.share, [0.25, 1.0])


class ConditionTableTest(unittest.TestCase):
    def test_each_group_shows_the_rms_of_its_own_stretches(self) -> None:
        slow = {("a", i): Stretch(i, 5.0, 1.0, (-1) ** i * 1.0, 0.0, math.nan) for i in range(10)}
        fast = {("a", i): Stretch(i, 95.0, 1.0, 3.0, 0.0, math.nan) for i in range(10, 20)}

        table = condition_table(CONDITIONS[0], {"msckf_x": {**slow, **fast}}, lambda s: s.yaw_deg)

        self.assertIn("| under 10 | 10 | 1.00 |", table)
        self.assertIn("| 90 and over | 10 | 3.00 |", table)
