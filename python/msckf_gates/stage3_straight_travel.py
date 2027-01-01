"""Stage 3 study: does the straight travel state help on real recordings?

While the filter takes the motion as straight travel at a constant speed, it ignores the features near the direction
of travel, or only keeps them from becoming landmarks. Each variant runs on the tracks of the goal check, varied like
there, and is compared with the defaults' runs stored there: the median ATE per recording, and the geometric mean of
the ratios. The share of images in the state tells whether a recording can be affected at all. No pass or fail.

  python -m msckf_gates.stage3_straight_travel [--datasets uzh euroc tumvi lamaria_rectified] [--reuse]

Needs the output of msckf_gates.stage3_goal_check.
"""

import argparse
import math
import shlex
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from msckf_gates.common import fnum, gate_out, read_csv
from msckf_gates.comparison import UZH_SUFFIX, cell, clear_run
from msckf_gates.goal_rule import Ates, median, verdict
from msckf_gates.sequences import Sequence
from msckf_gates.stage3_goal_check import (
    DATASETS,
    FILTER,
    REPEATS,
    Repeat,
    ate_or_lost,
    counted_recordings,
    our_dir,
)
from msckf_gates.stage3_noise_study import Setting, run_setting
from msckf_gates.stage3_repeat_study import varied

VARIANTS: dict[str, tuple[str, ...]] = {
    "defaults": (),  # as built now, against the stored runs: what later changes did
    "ignore20": ("--travel-cone", "20"),
    "ignore30": ("--travel-cone", "30"),
    "no_landmarks20": ("--travel-cone-landmarks", "20"),
}
DEFAULTS_FROM = "stage3_goal_check"


def variant_dir(seq: Sequence, variant: str, repeat: Repeat, out: Path) -> Path:
    return out / f"{seq.name}_{variant}_{repeat.noise:g}"


def tracks_of(log: Path) -> str:
    """The tracks a stored run used: the last of its --tracks."""
    with log.open() as lines:
        words = shlex.split(lines.readline())
    return words[len(words) - words[::-1].index("--tracks")]


def variant_run(seq: Sequence, variant: str, repeat: Repeat, out: Path) -> None:
    clear_run(variant_dir(seq, variant, repeat, out), ["est.txt"])
    tracks = tracks_of(Path(f"{our_dir(seq, repeat, gate_out(DEFAULTS_FROM))}.log"))
    options = (*FILTER, *VARIANTS[variant], "--tracks", str(tracks))
    run_setting(seq, varied(seq, Setting(variant, options), repeat.noise), [], out)


def make_runs(seqs: list[Sequence], out: Path, args: argparse.Namespace) -> None:
    with ThreadPoolExecutor(args.workers) as executor:
        jobs = [
            executor.submit(variant_run, seq, variant, repeat, out)
            for variant in args.variants
            for repeat in REPEATS
            for seq in seqs
            if not args.reuse or not (variant_dir(seq, variant, repeat, out) / "eval" / "metrics.csv").exists()
        ]
        for job in jobs:
            job.result()


def straight_share(frames: list[dict[str, str]]) -> float:
    """Percentage of the images taken as straight travel."""
    return 100 * float(np.mean([fnum(f["straight_travel"]) for f in frames]))


def ates_of(seqs: list[Sequence], variant: str, out: Path) -> Ates:
    return {s.name: [ate_or_lost(s, variant_dir(s, variant, r, out)) for r in REPEATS] for s in seqs}


def summary_row(variant: str, ates: Ates, defaults: Ates) -> str:
    v = verdict(ates, defaults)
    low, high = v.interval
    lost = ", ".join(v.ours_lost) or "none"
    return f"| {variant} | {v.ratio:.3f}x | {low:.2f} to {high:.2f} | {v.ours_better} of {v.compared} | {lost} |"


def section(dataset: str, seqs: list[Sequence], variants: list[str], out: Path) -> str:
    source = gate_out(DEFAULTS_FROM)
    defaults = {s.name: [ate_or_lost(s, our_dir(s, r, source)) for r in REPEATS] for s in seqs}
    ates = {v: ates_of(seqs, v, out) for v in variants}
    lines = [
        f"## {dataset}",
        "",
        "| Variant | ATE over the defaults' | 90 % interval | Better on | Lost |",
        "| --- | ---: | ---: | ---: | --- |",
        *(summary_row(v, ates[v], defaults) for v in variants),
        "",
        "| Recording | Straight, % of images | defaults, m | " + " | ".join(variants) + " |",
        "| --- |" + " ---: |" * (2 + len(variants)),
    ]
    for s in seqs:
        share = straight_share(read_csv(variant_dir(s, variants[0], REPEATS[0], out) / "frames.csv"))
        base = median(defaults[s.name])
        medians = [median(ates[v][s.name]) for v in variants]
        cells = [f"{cell(m)} ({m / base:.2f}x)" if math.isfinite(m / base) else cell(m) for m in medians]
        lines.append(f"| {s.name.removesuffix(UZH_SUFFIX)} | {share:.1f} | {cell(base)} | " + " | ".join(cells) + " |")
    return "\n".join([*lines, ""])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", choices=DATASETS, default=["uzh"])
    ap.add_argument("--variants", nargs="+", choices=VARIANTS, default=["ignore20", "ignore30", "no_landmarks20"])
    ap.add_argument("--only", default="", help="recordings whose name contains this")
    ap.add_argument("--reuse", action="store_true", help="keep the runs already scored")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out", default="stage3_straight_travel", help="gate_out subdirectory")
    args = ap.parse_args()

    out = gate_out(args.out)
    chosen = counted_recordings(args)
    make_runs([s for seqs in chosen.values() for s in seqs], out, args)
    text = "\n".join(section(d, seqs, args.variants, out) for d, seqs in chosen.items())
    (out / "report.md").write_text("# Straight travel state on real recordings\n\n" + text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
