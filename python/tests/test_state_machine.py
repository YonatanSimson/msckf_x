"""Tests of msckf_gates.stage3_state_machine on made-up runs."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from msckf_gates.common import GateReport
from msckf_gates.motion_states import DYNAMIC, STILL, STRAIGHT
from msckf_gates.stage3_state_machine import Rows, Verdict, add_checks, check_landings, judge_run, last_hit, total
from start_metrics import Poses

T = np.arange(0.0, 10.0, 0.05)


def truth_along_x(speed: float) -> Poses:
    p = np.column_stack([speed * T, np.zeros_like(T), np.zeros_like(T)])
    return Poses(T, p, Rotation.identity(len(T)))


def truth_on_a_bend(speed: float, yaw_rate: float) -> Poses:
    yaw = yaw_rate * T
    radius = speed / yaw_rate
    p = radius * np.column_stack([np.sin(yaw), 1.0 - np.cos(yaw), np.zeros_like(yaw)])
    return Poses(T, p, Rotation.from_rotvec(np.outer(yaw, [0.0, 0.0, 1.0])))


def flight(stop: float, end: float) -> Rows:
    times = np.arange(0.0, end, 0.05)
    return [{"t": str(t), "zero_velocity": str(int(t > stop)), "straight_travel": "0"} for t in times]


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

    def test_a_stop_fails_also_in_motion_that_is_neither_straight_nor_a_turn(self) -> None:
        for truth in (truth_on_a_bend(5.0, 0.07), truth_along_x(0.3)):
            verdict = judge_run("a", truth, frames_in(STILL))

            self.assertIn("cart: images called still while moving", failed_checks("cart", verdict))

    def test_straight_fails_only_where_nothing_travels_straight(self) -> None:
        verdict = judge_run("a", truth_along_x(1.0), frames_in(STRAIGHT))

        self.assertEqual(failed_checks("cart", verdict), [])
        self.assertEqual(failed_checks("uzh", verdict), ["uzh: images called straight, never true here"])

    def test_straight_outside_the_truth_still_counts(self) -> None:
        truth = truth_along_x(1.0)
        later = Poses(truth.t[100:], truth.p[100:], truth.R[100:])

        self.assertEqual(judge_run("a", later, frames_in(STRAIGHT)).straight, len(T))

    def test_the_last_hit_is_found_in_the_imu_data(self) -> None:
        quiet, hit = [0.0, 0.0, 9.8], [0.0, 50.0, 50.0]
        imu = np.array([[k * 1e9, 0.0, 0.0, 0.0, *acc] for k, acc in enumerate((quiet, hit, hit, quiet))])

        self.assertEqual(last_hit(imu), 2.0)
        self.assertIsNone(last_hit(imu[:1]))

    def test_a_hard_landing_must_be_seen_soon_after_the_hit(self) -> None:
        for stop, late in ((51.5, []), (58.0, ["uzh: hard landings not seen as a stop"])):
            report = GateReport("test")

            check_landings(report, [("a", 50.0, flight(stop, end=60.0))])

            self.assertEqual([c.name for c in report.checks if not c.passed], late)

    def test_a_recording_that_ends_at_the_landing_cannot_fail(self) -> None:
        report = GateReport("test")

        check_landings(report, [("a", 50.0, flight(stop=99.0, end=52.0))])

        self.assertTrue(all(c.passed for c in report.checks))

    def test_totals_add_up(self) -> None:
        run = judge_run("a", truth_along_x(0.0), frames_in(DYNAMIC))

        both = total([run, run])

        self.assertEqual((both.known[STILL], len(both.missed[STILL])), (2, 2))


if __name__ == "__main__":
    unittest.main()
