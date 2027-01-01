"""Tests of the straight travel study's scores."""

import tempfile
import unittest
from pathlib import Path

from msckf_gates import stage3_straight_travel as study


class StraightTravelStudyTest(unittest.TestCase):
    def test_share_counts_the_images_in_the_state(self) -> None:
        frames = [{"straight_travel": flag} for flag in ("0", "1", "0", "0")]

        self.assertEqual(study.straight_share(frames), 25.0)

    def test_the_last_tracks_of_the_stored_command_are_used(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "run.log"
            log.write_text("$ msckf_run --tracks old.csv --bias zero --tracks new.csv --out dir\noutput\n")

            self.assertEqual(study.tracks_of(log), "new.csv")

    def test_summary_compares_with_the_defaults(self) -> None:
        row = study.summary_row("ignore20", {"a": [0.5, 0.5, 0.5]}, {"a": [1.0, 1.0, 1.0]})

        self.assertEqual(row, "| ignore20 | 0.500x | 0.50 to 0.50 | 1 of 1 | none |")


if __name__ == "__main__":
    unittest.main()
