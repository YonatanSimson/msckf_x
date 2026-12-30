"""Tests of the simulation gate's parts."""

import argparse
import tempfile
import unittest
from pathlib import Path

import numpy as np

from msckf_gates import stage3_sim


def write_part(folder: Path, first_run: int, runs: int) -> Path:
    folder.mkdir()
    rows = [f"{r},{e},{r * 10 + e}" for r in range(first_run, first_run + runs) for e in range(3)]
    (folder / "epochs.csv").write_text("\n".join(["run,t,err", *rows]) + "\n")
    return folder / "epochs.csv"


class SimGateTest(unittest.TestCase):
    def test_parts_are_joined_by_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            parts = [write_part(Path(tmp) / "b", 3, 1), write_part(Path(tmp) / "a", 1, 2)]

            col, runs = stage3_sim.load(parts, 3)

            self.assertEqual(runs, 3)
            self.assertEqual(col("err")[:, 0].tolist(), [10.0, 20.0, 30.0])

    def test_a_missing_part_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            parts = [write_part(Path(tmp) / "a", 1, 2)]

            with self.assertRaises(ValueError):
                stage3_sim.load(parts, 3)

    def test_overconfidence_starts_when_the_mean_leaves_the_band(self) -> None:
        t = np.arange(0.0, 10.0, 0.5)
        nees = np.where(t < 5.0, 3.0, 9.0)

        self.assertAlmostEqual(stage3_sim.overconfident_from(t, nees, 5.0), 4.5)
        self.assertEqual(stage3_sim.overconfident_from(t, nees, 10.0), float("inf"))

    def test_only_the_cart_starts_from_static_initialization(self) -> None:
        args = argparse.Namespace(runs=5, duration=60.0, min_parallax=None, clones=None)

        starts = {s: "--static-start" in stage3_sim.part_cmd(args, (s, stage3_sim.DEFAULTS), 1, Path("out"))
                  for s in ("cart", "handheld", "fast_rotation")}  # fmt: skip

        self.assertEqual(starts, {"cart": True, "handheld": False, "fast_rotation": False})

    def test_the_last_part_has_only_the_runs_left(self) -> None:
        args = argparse.Namespace(runs=7, duration=1.0, min_parallax=None, clones=None)

        cmd = stage3_sim.part_cmd(args, ("cart", stage3_sim.DEFAULTS), 6, Path("out"))

        self.assertEqual(cmd[cmd.index("--runs") + 1], 2)
        self.assertIn("--landmarks", cmd)


if __name__ == "__main__":
    unittest.main()
