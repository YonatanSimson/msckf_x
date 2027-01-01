"""Tests of msckf_gates.stage3_state_machine on made-up runs."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from msckf_gates.common import GateReport
from msckf_gates.motion_states import DYNAMIC, STILL, STRAIGHT
from msckf_gates.stage3_state_machine import Rows, Verdict, add_checks, judge_run, landing_seen, total
from start_metrics import Poses

T = np.arange(0.0, 10.0, 0.05)


def truth_along_x(speed: float) -> Poses:
    p = np.column_stack([speed * T, np.zeros_like(T), np.zeros_like(T)])
    return Poses(T, p, Rotation.identity(len(T)))


def frames_in(state: str) -> Rows:
    still, straight = str(int(state == STILL)), str(int(state == STRAIGHT))
    return [{"t": str(t), "zero_velocity": still, "straight_travel": straight} for t in T]


def failed_checks(name: str, verdict: Verdict) -> list[str]:
    report = GateReport("test")
    add_checks(report, name, verdict)
    return [c.name for c in report.checks if not c.passed]


class StateMachineTest(unittest.TestCase):
    def test_the_right_state_passes(self) -> None:
        for speed, state in ((0.0, STILL), (1.0, STRAIGHT)):
            self.assertEqual(failed_checks("cart", judge_run("a", truth_along_x(speed), frames_in(state))), [])

    def test_a_missed_stop_fails_and_is_named(self) -> None:
        verdict = judge_run("a", truth_along_x(0.0), frames_in(DYNAMIC))

        self.assertEqual(failed_checks("cart", verdict), ["cart: still stays not followed"])
        self.assertTrue(verdict.missed[STILL][0].startswith("a at "))

    def test_a_recorded_stop_must_be_entered_but_may_be_left_early(self) -> None:
        frames = frames_in(STILL)[: len(T) // 2] + frames_in(DYNAMIC)[len(T) // 2 :]

        self.assertEqual(failed_checks("euroc", judge_run("a", truth_along_x(0.0), frames)), [])
        self.assertEqual(
            failed_checks("cart", judge_run("a", truth_along_x(0.0), frames)), ["cart: still stays not followed"]
        )
        never = judge_run("a", truth_along_x(0.0), frames_in(DYNAMIC))
        self.assertEqual(failed_checks("euroc", never), ["euroc: stops never entered"])

    def test_a_stop_while_moving_fails(self) -> None:
        verdict = judge_run("a", truth_along_x(1.0), frames_in(STILL))

        self.assertIn("cart: images called still while moving", failed_checks("cart", verdict))

    def test_straight_fails_only_where_nothing_travels_straight(self) -> None:
        verdict = judge_run("a", truth_along_x(1.0), frames_in(STRAIGHT))

        self.assertEqual(failed_checks("cart", verdict), [])
        self.assertEqual(failed_checks("uzh", verdict), ["uzh: images called straight, never true here"])

    def test_straight_outside_the_truth_still_counts(self) -> None:
        truth = truth_along_x(1.0)
        later = Poses(truth.t[100:], truth.p[100:], truth.R[100:])

        self.assertEqual(judge_run("a", later, frames_in(STRAIGHT)).straight, len(T))

    def test_a_hard_landing_must_be_seen_soon_after_the_hit(self) -> None:
        def flight(stop: float) -> Rows:
            times = np.arange(0.0, 117.0, 0.05)
            return [{"t": str(t), "zero_velocity": str(int(t > stop)), "straight_travel": "0"} for t in times]

        self.assertTrue(landing_seen("uzh_indoor_forward_7_snapdragon_with_gt", flight(108.5)))
        self.assertFalse(landing_seen("uzh_indoor_forward_7_snapdragon_with_gt", flight(116.0)))
        self.assertTrue(landing_seen("uzh_indoor_forward_10_snapdragon_with_gt", flight(116.0)))

    def test_totals_add_up(self) -> None:
        run = judge_run("a", truth_along_x(0.0), frames_in(DYNAMIC))

        both = total([run, run])

        self.assertEqual((both.known[STILL], len(both.missed[STILL])), (2, 2))


if __name__ == "__main__":
    unittest.main()
