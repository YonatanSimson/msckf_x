"""Tests of the landmark study's tables."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from msckf_gates import stage3_sim_landmarks as study


def drive(turns: tuple[tuple[float, float], ...], stop: float = 99.0) -> list[dict[str, str]]:
    """Rows of trajectory.csv: 30 s at 1 m/s from t = 9 s on, turning at 0.3 rad/s in between, at rest from `stop`."""
    t = np.arange(9.0, 39.0, 0.05)
    turning = np.any([(t >= a) & (t < b) for a, b in turns], axis=0)
    yaw = np.cumsum(0.3 * 0.05 * turning)
    x, y = (np.cumsum(0.05 * (t < stop) * f(yaw)) for f in (np.cos, np.sin))
    values = zip(t, x, y, np.sin(yaw / 2), np.cos(yaw / 2))
    return [
        {"run": "1", "t": str(a), "x": str(b), "y": str(c), "z": "0", "qx": "0", "qy": "0", "qz": str(d), "qw": str(e)}
        for a, b, c, d, e in values
    ]


class SimLandmarksTest(unittest.TestCase):
    def test_the_straight_ends_before_the_turn(self) -> None:
        start, end = study.first_straight(drive(turns=((23.0, 33.0),)))

        self.assertAlmostEqual(start, 9.0 + study.WARM_UP_S, delta=0.06)
        self.assertTrue(21.9 <= end <= 23.0, end)

    def test_the_straight_ends_before_a_stop(self) -> None:
        self.assertLessEqual(study.first_straight(drive(turns=((38.0, 39.0),), stop=20.0))[1], 20.0)

    def test_a_start_in_a_turn_counts_from_the_end_of_it(self) -> None:
        start, _ = study.first_straight(drive(turns=((9.0, 20.0),)))

        self.assertGreaterEqual(start, 20.0)

    def test_every_run_has_a_straight_of_its_own(self) -> None:
        runs, t = np.array([1, 1, 2, 2]), np.array([5.0, 15.0, 5.0, 15.0])

        on = study.on_straight(runs, t, {1: (0.0, 10.0), 2: (10.0, 20.0)})

        self.assertEqual(on.tolist(), [True, False, False, True])

    def test_results_of_another_command_are_not_reused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "epochs.csv").write_text("run,t\n")
            (Path(tmp) / "run.log").write_text("$ sim --duration 30\nout\n")

            self.assertTrue(study.finished(Path(tmp), ["sim", "--duration", 30]))
            self.assertFalse(study.finished(Path(tmp), ["sim", "--duration", 60]))

    def test_landmarks_are_grouped_by_angle(self) -> None:
        rows = [[1, 5, 5, 0.2, 0.1, 2], [1, 5, 9, -0.2, 0.1, 4], [1, 5, 50, 0.1, 0.1, 7]]

        table = study.angle_rows(np.array(rows, dtype=float))

        self.assertEqual(table, ["| 0-10 | 2 | 3.0 | 2.00 | 10.0 |", "| 45-90 | 1 | 7.0 | 1.00 | 10.0 |"])


if __name__ == "__main__":
    unittest.main()
