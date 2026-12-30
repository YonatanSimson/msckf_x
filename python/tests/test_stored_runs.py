"""Tests of the medians taken from runs already on disk."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from msckf_gates.stage3_repeat_study import Repeats
from msckf_gates.stage3_stored_runs import ratio_lines, run_dirs


def make_run(folder: Path, name: str) -> None:
    (folder / name).mkdir()
    for file in ("est.txt", "run.csv"):
        (folder / name / file).touch()


class RunDirsTest(unittest.TestCase):
    def test_a_sequence_with_a_missing_variation_has_no_runs(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            runs = Path(folder)
            for name in ("a_x_1", "a_x_0.9", "a_x_1.1", "b_x_1", "b_x_0.9"):
                make_run(runs, name)
            a: Any = SimpleNamespace(name="a")
            b: Any = SimpleNamespace(name="b")

            found = [d.name for d in run_dirs(runs, a, "x")]

            self.assertEqual(found, ["a_x_1", "a_x_0.9", "a_x_1.1"])
            self.assertEqual(run_dirs(runs, b, "x"), [])


class RatioLinesTest(unittest.TestCase):
    def test_ratio_is_over_the_sequences_both_settings_have(self) -> None:
        first = {n: Repeats((0.1, 0.2, 0.3), 0, 5.0) for n in ("a", "b")}
        second = {"a": Repeats((0.1, 0.1, 9.0), 1, 5.0)}

        row = ratio_lines({"first": first, "second": second}).splitlines()[3]

        self.assertEqual(row, "| second | 0.500x | 1 of 1 | 1 |")


if __name__ == "__main__":
    unittest.main()
