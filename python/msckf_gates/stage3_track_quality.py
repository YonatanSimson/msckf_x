"""Stage 3 study: does our tracker drift or lose features more than others? (msckf_gates.track_quality)

Scores tracks on EuRoC against ground-truth poses: our variants and OpenVIO (msckf_gates.stage3_tracker_study), and
Basalt, visloc and OKVIS2 (msckf_gates.reference_tracks). Makes the missing ones.
For our tracker also which check dropped the features. A study: its one check is that every sequence was scored.

  python -m msckf_gates.stage3_track_quality [--sequences V1_03 V2_02] [--variants ours openvio]
"""

import argparse
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from msckf_gates import sequences
from msckf_gates.common import GateReport, fnum, gate_out, read_csv
from msckf_gates.reference_tracks import EUROC_SIZE, WRITERS, make_reference_tracks
from msckf_gates.sequences import Sequence
from msckf_gates.stage3_noise_study import dataset_sequences
from msckf_gates.stage3_tracker_study import OPENVIO, OURS, make_tracks, tracks_path
from msckf_gates.track_quality import Drift, Loss, missing_images, score_tracks

AGES = (1, 5, 10, 20, 40)  # images
FAR_PX = 3.0
MAX_MISSING = 0.01
SPEEDS = (0.0, 5.0, 15.0, 30.0, np.inf)  # px per image
DEFAULTS = ["ours", "ours_fb1.0", "klt", *WRITERS, "openvio", "openvio_refound"]
CAUSES = ("lost_klt", "rejected_fb", "rejected_ransac")
GROUPS = {
    "Machine Hall": ("MH_",),
    "Easy Vicon": ("V1_01", "V1_02", "V2_01"),
    "Hard Vicon": ("V1_03", "V2_02", "V2_03"),
}
Scores = dict[tuple[str, str], tuple[Drift, Loss]]  # by variant and sequence


def at_age(drift: Drift, age: int) -> np.ndarray:
    return drift.error_px[drift.age == age]


def drift_cells(drift: Drift) -> list[str]:
    errors = [at_age(drift, age) for age in AGES]
    return [f"{np.median(e):.2f} / {np.mean(e > FAR_PX):.1%}" if len(e) else "-" for e in errors]


def good_cells(drift: Drift) -> list[str]:
    """Features that reached an age and are still on target: what early losses and drift leave together."""
    return [f"{np.sum(at_age(drift, age) <= FAR_PX)}" for age in AGES[1:]]


def loss_cells(loss: Loss) -> list[str]:
    bins = [(loss.speed_px >= low) & (loss.speed_px < high) for low, high in zip(SPEEDS, SPEEDS[1:])]
    return [f"{loss.lost.mean():.1%}", f"{loss.regained.mean():.1%}"] + [
        f"{loss.lost[b].mean():.1%}" if b.any() else "-" for b in bins
    ]


def pooled(scores: list[tuple[Drift, Loss]]) -> tuple[Drift, Loss]:
    drifts, losses = [s[0] for s in scores], [s[1] for s in scores]
    return (
        Drift(np.concatenate([d.age for d in drifts]), np.concatenate([d.error_px for d in drifts])),
        Loss(
            np.concatenate([x.speed_px for x in losses]),
            np.concatenate([x.lost for x in losses]),
            np.concatenate([x.regained for x in losses]),
        ),
    )


def table(columns: list[str], rows: list[list[str]]) -> str:
    lines = [columns, ["---"] * 2 + ["---:"] * (len(columns) - 2), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def score_rows(scores: Scores, cells: Callable[[tuple[Drift, Loss]], list[str]]) -> list[list[str]]:
    """Rows per group of sequences and per sequence, for every variant."""
    names = list(dict.fromkeys(name for _, name in scores))
    variants = list(dict.fromkeys(variant for variant, _ in scores))
    groups = {g: [n for n in names if any(part in n for part in parts)] for g, parts in GROUPS.items()}
    chosen = {g: members for g, members in groups.items() if members} | {n: [n] for n in names}
    return [[g, v, *cells(pooled([scores[v, n] for n in members]))] for g, members in chosen.items() for v in variants]


def cause_rows(names: list[str], variants: list[str], tracks_out: Path) -> list[list[str]]:
    """Per image step of a feature, how often each check of our tracker dropped it."""
    rows = []
    for name in names:
        for variant in variants:
            frames = read_csv(tracks_path(name, variant, tracks_out).parent / "partial" / "frames.csv")
            total = {c: sum(fnum(f[c]) for f in frames) for c in ("tracked", *CAUSES)}
            rows.append([name, variant, *(f"{total[c] / sum(total.values()):.1%}" for c in CAUSES)])
    return rows


def make_missing(seq: Sequence, variant: str, tracks_out: Path) -> None:
    if variant in WRITERS:
        make_reference_tracks(seq, variant, tracks_path(seq.name, variant, tracks_out))
    else:
        make_tracks(seq, variant, tracks_out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sequences", nargs="+", default=[""], help="parts of the names to run")
    ap.add_argument("--variants", nargs="+", choices=[*OURS, *OPENVIO, *WRITERS], default=DEFAULTS)
    ap.add_argument("--tracks", default="stage3_tracker_study_euroc", help="gate_out subdirectory of the tracker study")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="stage3_track_quality", help="gate_out subdirectory")
    args = ap.parse_args()
    out, tracks_out = gate_out(args.out), gate_out(args.tracks)
    seqs = sequences.matching(dataset_sequences("euroc"), args.sequences)
    jobs = [(seq, variant) for seq in seqs for variant in args.variants]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(make_missing, *zip(*jobs), [tracks_out] * len(jobs)))
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        scored = {
            (v, s.name): ex.submit(score_tracks, tracks_path(s.name, v, tracks_out), Path(s.cam[1]), EUROC_SIZE)
            for s, v in jobs
        }
        scores = {key: future.result() for key, future in scored.items()}
        paths = [tracks_path(s.name, v, tracks_out) for s, v in jobs]
        missing = list(ex.map(missing_images, paths, [Path(s.cam[1]) for s, _ in jobs]))
    report = GateReport("Stage 3 study: drift and loss of feature tracks")
    report.check("sequences without a score", sum(len(d.age) == 0 for d, _ in scores.values()), "<=", 0)
    report.check("largest share of images without a feature", max(missing), "<=", MAX_MISSING)
    status = report.finish(out)
    drift_columns = ["Sequence", "Tracks", *(f"age {a}" for a in AGES)]
    speeds = [f"{low:.0f}-{high:.0f} px" for low, high in zip(SPEEDS, SPEEDS[1:])]
    loss_columns = ["Sequence", "Tracks", "All", "Regained", *speeds]
    text = "\n\n".join([
        f"Drift: median distance from the epipolar line in px / share above {FAR_PX:.0f} px, by age in images",
        table(drift_columns, score_rows(scores, lambda s: drift_cells(s[0]))),
        f"Features that reached the age and are within {FAR_PX:.0f} px of the line, count",
        table(["Sequence", "Tracks", *drift_columns[3:]], score_rows(scores, lambda s: good_cells(s[0]))),
        "Lost in view, per feature and image: all, those found again later, all by predicted motion",
        table(loss_columns, score_rows(scores, lambda s: loss_cells(s[1]))),
        "What dropped the features of our trackers, per feature and image (leaving the image counts as not aligned)",
        table(["Sequence", "Tracks", "Not aligned", "Forward-backward", "Epipolar"],
              cause_rows([s.name for s in seqs], [v for v in args.variants if v in OURS], tracks_out)),
    ])  # fmt: skip
    with open(out / "report.md", "a") as f:
        f.write(f"\n{text}\n")
    print(text)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
