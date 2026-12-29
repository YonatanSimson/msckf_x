"""The three-run study: its variations, medians and table."""

import argparse
import math
import unittest
from pathlib import Path
from unittest import mock

from msckf_gates import stage3_repeat_study as study
from msckf_gates.common import GateReport
from msckf_gates.sequences import Sequence
from msckf_gates.stage3_noise_study import Setting


def sequence(noise_scale: str) -> Sequence:
    noise = ("--imu-noise-scale", noise_scale, "--pixel-sigma", "2")
    return Sequence("euroc_X", [], [], Path("gt.csv"), "zero", Path("imu.yaml"), noise)


class RepeatStudyTest(unittest.TestCase):
    def test_variation_scales_the_sequences_own_noise(self) -> None:
        setting = study.varied(sequence("4"), Setting("fej", ("--clones", "11")), 0.9)

        self.assertEqual(setting.options, ("--clones", "11", "--filter-imu-noise-scale", "3.6"))
        self.assertEqual(setting.label, "fej_0.9")

    def test_variation_scales_the_settings_own_noise(self) -> None:
        setting = study.varied(sequence("4"), Setting("x2", ("--filter-imu-noise-scale", "2")), 1.1)

        self.assertEqual(setting.options[-2:], ("--filter-imu-noise-scale", "2.2"))

    def test_options_can_name_the_sequence(self) -> None:
        seq = sequence("4")

        setting = study.varied(seq, Setting("klt", ("--tracks", "klt/{sequence}/tracks.csv")), 1.0)

        self.assertEqual(setting.options[1], f"klt/{seq.name}/tracks.csv")

    def test_setting_without_a_label_is_refused(self) -> None:
        for text in ("--landmarks 50", "=--landmarks 50"):
            with self.assertRaises(argparse.ArgumentTypeError):
                study.parse_setting(text)

    def test_repeats_give_median_and_spread(self) -> None:
        repeats = study.Repeats((0.2, 0.1, 0.4), 0, 2.0)

        self.assertEqual(repeats.median_m, 0.2)
        self.assertEqual(repeats.spread, 4.0)

    def test_setting_is_parsed_with_quoted_options(self) -> None:
        setting = study.parse_setting("lm50=--no-fej --landmarks 50")

        self.assertEqual(setting, Setting("lm50", ("--no-fej", "--landmarks", "50")))

    def test_ratio_uses_sequences_both_settings_finished(self) -> None:
        first = {"a": study.Repeats((0.1, 0.1, 0.1), 0, 1.0)}
        runs = {"a": study.Repeats((0.2, 0.2, 0.2), 1, 1.0), "b": study.Repeats((9.0, 9.0, 9.0), 3, 1.0)}
        report = GateReport("t")

        with mock.patch.object(study, "openvins_ate", return_value=math.inf):
            study.record_setting(report, "s", runs, first)

        values = {r["name"]: r["value"] for r in report.records}
        self.assertAlmostEqual(values["s: median ATE / first setting, geometric mean"], 2.0)
        self.assertEqual(values["s: runs lost"], 1)
        self.assertNotIn("OpenVINS", report.notes[0])

    def test_table_marks_a_failed_setting(self) -> None:
        table = {"x": {"a": study.Repeats((0.1, 0.2, 0.3), 0, 1.0)}, "y": {}}

        with mock.patch.object(study, "openvins_ate", return_value=0.5):
            text = study.ate_table(table)

        self.assertIn("| a | 0.500 | 0.200 (0.100-0.300) | failed |", text)


if __name__ == "__main__":
    unittest.main()
