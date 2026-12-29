"""OpenVIO's feature tracks of our sequences, for msckf_run --tracks.

Tells the front end from the filter: msckf_run on these tracks shows what
OpenVIO's tracker alone would gain. The method is OpenVIO's, in two versions:

  klt      its frame-to-frame tracker
  refound  also with the landmarks it finds again (needs its estimator)

OpenVIO tracks 50 features until it has initialized; here it tracks its full
number from the first image, because msckf_run initializes from these tracks.

Needs tools/openvio_tracks (see its CMakeLists.txt), built in the build folder.

  python -m msckf_gates.openvio_tracks [--sequences V1_03 V2_03] [--workers 8]
  python -m msckf_gates.stage3_repeat_study --datasets euroc \\
      --setting "ours=--landmarks 50 --settled-velocity-sigma 0.2" \\
      --setting "klt=--landmarks 50 --settled-velocity-sigma 0.2 \\
                 --tracks ../gate_out/openvio_tracks/klt/{sequence}/tracks.csv"
"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from msckf_gates import sequences
from msckf_gates.common import gate_out, read_csv, run, tool
from msckf_gates.openvio_data import options, prepared_dir
from msckf_gates.openvio_runs import config_of, prepared
from msckf_gates.sequences import Sequence
from msckf_gates.stage3_noise_study import dataset_sequences

VERSIONS: dict[str, tuple[str, ...]] = {"klt": ("estimator.landmark_dormant_time=0",), "refound": ()}
FULL_FROM_START = "initializer.max_features=200"
DATASETS = ("euroc", "tumvi")  # not uzh: its prepared images carry the camera time shift msckf_run adds itself
LONG_TRACK = 12  # images: the filter's window


@dataclass(frozen=True)
class TrackSummary:
    features: float  # per image, median
    fewest: int  # in one image
    mean_length: float  # images, seen from a feature: how long the track of an observation is
    long_share: float  # of the observations, in tracks of LONG_TRACK images or more


def summarize(tracks: Path) -> TrackSummary:
    rows = read_csv(tracks)
    per_image = list(Counter(r["frame"] for r in rows).values())
    lengths = np.array(list(Counter(r["track"] for r in rows).values()))
    observations = lengths.sum()
    return TrackSummary(
        features=float(np.median(per_image)),
        fewest=min(per_image),
        mean_length=float((lengths**2).sum() / observations),
        long_share=float(lengths[lengths >= LONG_TRACK].sum() / observations),
    )


def tracks_path(seq: Sequence, version: str, out: Path) -> Path:
    return out / version / seq.name / "tracks.csv"


def export(seq: Sequence, version: str, out: Path) -> None:
    export_with(seq, VERSIONS[version], tracks_path(seq, version, out))


def export_with(seq: Sequence, changes: tuple[str, ...], tracks: Path) -> None:
    """OpenVIO's tracks with changes to its settings (section.key=value)."""
    tracks.parent.mkdir(parents=True, exist_ok=True)
    tracks.unlink(missing_ok=True)
    partial = tracks.with_suffix(".partial")
    config, settings = config_of(seq)
    overrides = [o.removeprefix("--") for o in options(settings)] + [FULL_FROM_START, *changes]
    with prepared(seq, tracks.parent / "prepare.log"):
        exporter = tool("openvio_tracks/openvio_tracks")
        run([exporter, prepared_dir(seq), config, partial, *overrides], log=tracks.parent / "run.log")
    partial.rename(tracks)


def summary_table(seqs: list[Sequence], out: Path) -> str:
    """Our tracks next to the exported ones."""
    versions = {v: {seq.name: tracks_path(seq, v, out) for seq in seqs} for v in VERSIONS}
    return track_table({"ours": {seq.name: sequences.tracks_csv(seq) for seq in seqs}} | versions)


def track_table(tracks: dict[str, dict[str, Path]]) -> str:
    """Summaries of tracks.csv files given by label and sequence name."""
    lines = [
        "| Sequence | Tracks | Features | Fewest | Mean length | In long tracks |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for name in next(iter(tracks.values())):
        for label, paths in tracks.items():
            s = summarize(paths[name])
            lines.append(
                f"| {name} | {label} | {s.features:.0f} | {s.fewest} | {s.mean_length:.1f} | {s.long_share:.0%} |"
            )
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=DATASETS, default="euroc")
    ap.add_argument("--sequences", nargs="+", default=[""], help="parts of the names to run, default all")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    out = gate_out("openvio_tracks")
    seqs = sequences.matching(dataset_sequences(args.dataset), args.sequences)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        exports = [ex.submit(export, seq, version, out) for seq in seqs for version in VERSIONS]
    for finished in exports:
        finished.result()
    print(summary_table(seqs, out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
