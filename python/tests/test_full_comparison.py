"""Tests of the report that puts msckf_x next to other systems."""

import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from msckf_gates.stage3_full_comparison import Column, our_column, our_lost_runs, our_names, summary_table


class SummaryTableTest(unittest.TestCase):
    def test_lost_and_missing_runs_are_counted_and_left_out_of_the_ratio(self) -> None:
        names = ["a", "b", "c"]
        ours = Column("ours", {"a": 0.1, "b": 0.1, "c": 0.1}, dict.fromkeys(names, 10.0))
        other = Column("other", {"a": 0.2, "b": math.inf, "c": math.nan}, {"a": 12.0, "b": 12.0, "c": math.nan})

        row = summary_table(ours, [other], names).splitlines()[2]

        self.assertEqual(row, "| other | 0.50x | 1 | 1 | 1 | 1 | 2.0 |")


class OurNamesTest(unittest.TestCase):
    def test_a_longer_setting_with_the_same_ending_is_left_out(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            for run in ("euroc_V1_01_w20_1", "euroc_V1_01_openvio_w20_1", "euroc_V1_02_w20_1"):
                (Path(folder) / run).mkdir()

            self.assertEqual(our_names(Path(folder), "w20"), ["euroc_V1_01", "euroc_V1_02"])


class OurColumnTest(unittest.TestCase):
    def test_one_lost_run_of_three_is_hidden_by_the_median_but_counted(self) -> None:
        with (
            tempfile.TemporaryDirectory() as folder,
            mock.patch("msckf_gates.stage3_full_comparison.ate_of", side_effect=[0.1, 0.3, math.inf] * 2),
        ):
            column = our_column(Path(folder), "w20", ["a"])
            lost = our_lost_runs(Path(folder), "w20", ["a"])

        self.assertEqual(column.ates_m["a"], 0.3)
        self.assertEqual(lost, 1)


if __name__ == "__main__":
    unittest.main()
