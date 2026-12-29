"""Tests of the track summary that compares front ends."""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from msckf_gates import openvio_tracks, sequences
from msckf_gates.openvio_tracks import summarize


class TrackSummaryTest(unittest.TestCase):
    def test_lengths_are_weighted_by_observations(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            tracks = Path(folder) / "tracks.csv"
            long_track = [f"{frame},0,1,0,0" for frame in range(12)]
            short_tracks = [f"0,0,{track},0,0" for track in range(2, 6)]
            tracks.write_text("\n".join(["frame,t_ns,track,u,v", *long_track, *short_tracks]) + "\n")

            summary = summarize(tracks)

        self.assertEqual((summary.features, summary.fewest), (1.0, 1))
        self.assertAlmostEqual(summary.mean_length, (12 * 12 + 4) / 16)
        self.assertAlmostEqual(summary.long_share, 12 / 16)

    def test_sequences_are_chosen_by_parts_of_their_names(self) -> None:
        seqs = sequences.euroc(Path("euroc"), ["V1_01_easy", "V1_03_difficult", "V2_03_difficult"])

        chosen = sequences.matching(seqs, ["V1_03", "V2"])

        self.assertEqual([s.name for s in chosen], ["euroc_V1_03_difficult", "euroc_V2_03_difficult"])

    def test_a_part_without_a_sequence_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "NOPE"):
            sequences.matching(sequences.euroc(Path("euroc")), ["V1_03", "NOPE"])

    def test_a_failed_export_leaves_no_tracks(self) -> None:
        seq = sequences.euroc(Path("euroc"), ["V1_03_difficult"])[0]
        with tempfile.TemporaryDirectory() as folder:
            tracks = openvio_tracks.tracks_path(seq, "klt", Path(folder))
            tracks.parent.mkdir(parents=True)
            tracks.write_text("from an earlier export\n")
            with (
                mock.patch.object(openvio_tracks, "config_of", return_value=("config.yaml", {})),
                mock.patch.object(openvio_tracks, "prepared"),
                mock.patch.object(openvio_tracks, "tool", return_value="openvio_tracks"),
                mock.patch.object(openvio_tracks, "run", side_effect=RuntimeError("image not read")),
                self.assertRaises(RuntimeError),
            ):
                openvio_tracks.export(seq, "klt", Path(folder))

            self.assertFalse(tracks.exists())


if __name__ == "__main__":
    unittest.main()
