"""Tests of the front end study."""

import unittest
from pathlib import Path

from msckf_gates import stage3_tracker_study as study
from msckf_gates.common import FEJ_ONLY
from msckf_gates.stage3_repeat_study import Repeats


class TrackerStudyTest(unittest.TestCase):
    def test_filter_reads_the_tracks_of_the_variant(self) -> None:
        setting = study.filter_setting("klt", "landmarks", Path("out"))

        self.assertEqual(setting.options[-2:], ("--tracks", "out/tracks/klt/{sequence}/tracks.csv"))
        self.assertIn("--landmarks", setting.options)

    def test_modes_with_fej_do_not_depend_on_the_defaults_of_the_filter(self) -> None:
        with_fej = [options for options in study.MODES.values() if "--no-fej" not in options]

        for options in [*with_fej, FEJ_ONLY]:
            for pinned in ("--landmarks", "--settled-velocity-sigma", "--settled-travel"):
                self.assertIn(pinned, options)

    def test_ratio_is_to_the_reference_of_the_mode(self) -> None:
        ates = {"today": 0.4, "fej": 0.2, "landmarks": 0.1}
        table = {f"ours_{mode}": {"a": Repeats((ate,) * 3, 0, 1.0)} for mode, ate in ates.items()}
        table |= {f"klt_{mode}": {"a": Repeats((0.1,) * 3, 1, 1.0)} for mode in ates}

        references = {"today": "ours_today", "fej": "ours_fej", "landmarks": "ours_today"}

        rows = study.ratio_table(table, ["ours", "klt"], references).splitlines()

        self.assertEqual(rows[-1], "| klt | 0.25x, 1 lost | 0.50x, 1 lost | 0.25x, 1 lost |")


if __name__ == "__main__":
    unittest.main()
