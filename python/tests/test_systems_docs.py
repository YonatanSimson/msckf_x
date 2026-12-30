"""Tests of writing the systems tables into the documents."""

import unittest

from msckf_gates.stage3_systems_docs import BEGIN, END, replace_marked, summary_rows

REPORT = """## X

Over 2 of 3 sequences.

| System | Finished | ATE, m | ARE, deg | Yaw drift | Scale | Change | NEES yaw | NEES tilt | NEES position |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| a | 3 of 3 | 0.1 | 1 | 5 | 6 | 7 | 2 | 3 | 4 |
| b | 1 of 3 | - | - | - | - | - | - | - | - |

| Sequence | a | b |
"""


class SummaryRowsTest(unittest.TestCase):
    def test_systems_without_a_common_score_are_left_out(self) -> None:
        self.assertEqual(summary_rows("X", REPORT), ["| **X** (2 of 3) | a | 0.1 | 1 | 5 | 6 | 7 | 2 | 3 | 4 |"])


class ReplaceMarkedTest(unittest.TestCase):
    def test_only_the_text_between_the_markers_changes(self) -> None:
        self.assertEqual(replace_marked(f"p{BEGIN}old{END}q", "new"), f"p{BEGIN}\n\nnew\n\n{END}q")

    def test_a_document_without_markers_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            replace_marked("text", "new")
