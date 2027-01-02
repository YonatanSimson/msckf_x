"""Stage 3 study: which part of the front end the filter gains from.

OpenVIO's tracks halve our error in the hard Vicon rooms (msckf_gates.openvio_tracks). Each variant here changes one
thing in our tracker (the Basalt flow), in our OpenCV KLT or in OpenVIO's tracker. The filter runs on every variant's
tracks in three modes: as today (no FEJ), with FEJ only, and with FEJ and landmarks; medians of varied runs
(stage3_repeat_study). Ratios are to our tracks in the same mode, geometric means over the sequences. A study: its
one check is that no run failed. Existing tracks are reused: delete the tracks folder after a change to a tracker.

  python -m msckf_gates.stage3_tracker_study [--dataset euroc] [--sequences V1_01 V1_03 V2_02 V2_03]
      [--variants ours klt ...]
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from msckf_gates import openvio_tracks, sequences
from msckf_gates.common import DEFAULT_FILTER, KEEP_FEATURES, GateReport, basalt_flow_args, gate_out, run, tool
from msckf_gates.sequences import Sequence, grid_px
from msckf_gates.stage3_noise_study import Setting, dataset_sequences, geometric_mean
from msckf_gates.stage3_repeat_study import Table, ate_table, run_table

HARD_VICON = ["V1_01", "V1_03", "V2_02", "V2_03"]  # the first is the control
REFERENCE = "ours"
KLT = ("--tracker", "klt", "--mask-valid")
NO_WAIT = ("--settled-travel", "0")
SKIP, BACK = ("--skip-failed-levels",), ("--backward-from-start",)
PATCH, EPIPOLAR = ("--basalt-type", "patch"), ("--epipolar-px", "1")
CANDIDATE = tuple(KEEP_FEATURES)  # adopted, then without NIGHT_PATCH
OURS: dict[str, tuple[str, ...]] = (
    {  # tracker_eval options after Basalt's (basalt_flow_args); the last of a repeated one counts
        REFERENCE: (),
        "ours_fb0.3": ("--fb-dist2", "0.09"),
        "ours_fb0.5": ("--fb-dist2", "0.25"),
        "ours_fb1.0": ("--fb-dist2", "1.0"),
        "ours_dense": ("--grid", "40"),
        "ours_fb0.5_dense": ("--fb-dist2", "0.25", "--grid", "40"),
        "ours_fb1.0_dense": ("--fb-dist2", "1.0", "--grid", "40"),
        "ours_it20": ("--iterations", "20"),
        "ours_lv4": ("--levels", "4"),
        "ours_lv5": ("--levels", "5"),
        "ours_it20_lv4": ("--iterations", "20", "--levels", "4"),
        "ours_skip": SKIP,
        "ours_skip_lv4": (*SKIP, "--levels", "4"),
        "ours_skip_lv5": (*SKIP, "--levels", "5"),
        "ours_back": BACK,
        "ours_skip_lv4_back": (*SKIP, "--levels", "4", *BACK),
        "ours_patch": PATCH,
        "ours_patch_skip_lv4_back": (*PATCH, *SKIP, "--levels", "4", *BACK),
        "ours_patch_epi": (*PATCH, *EPIPOLAR),
        "ours_patch_skip_lv4": (*PATCH, *SKIP, "--levels", "4"),
        "ours_patch_skip_lv4_epi": (*PATCH, *SKIP, "--levels", "4", *EPIPOLAR),
        "ours_skip_lv4_back_epi": CANDIDATE,
        "klt": KLT,
        "klt_no_ransac": (*KLT, "--no-ransac"),
        "klt_20px": (*KLT, "--min-distance", "20"),
    }
)
NO_REFINDING = openvio_tracks.VERSIONS["klt"]
OPENVIO: dict[str, tuple[str, ...]] = {
    "openvio": NO_REFINDING,
    "openvio_refound": openvio_tracks.VERSIONS["refound"],
    "openvio_fb0.2": (*NO_REFINDING, "feature_tracker.max_forward_backward_error=0.2"),
    "openvio_window11": (*NO_REFINDING, "feature_tracker.window_size=11"),
    "openvio_no_gain": (*NO_REFINDING, "feature_tracker.gain_compensation=0"),
    "openvio_135": (*NO_REFINDING, "feature_tracker.max_features=135", "initializer.max_features=135"),
}
SETTLED = ("--settled-velocity-sigma", "0.2")
LANDMARKS = (*SETTLED, *NO_WAIT, "--landmarks", "50")
MODES: dict[str, tuple[str, ...]] = {
    "today": ("--no-fej",),
    "fej": (*SETTLED, *NO_WAIT, "--landmarks", "0"),
    "landmarks": LANDMARKS,
    **{f"landmarks_travel{m}": (*SETTLED, "--landmarks", "50", "--settled-travel", m) for m in ("0.5", "1", "2")},
    "landmarks_travel0.5_center3": (
        *DEFAULT_FILTER,
        *("--image-center-sigma", "3"),
    ),
    "landmarks_drift0.25": (*LANDMARKS, "--landmark-drift", "0.25"),
    "landmarks_drift0.5": (*LANDMARKS, "--landmark-drift", "0.5"),
    "landmarks_drift1": (*LANDMARKS, "--landmark-drift", "1"),
    "landmarks_drift0.5_1px": (
        *(*LANDMARKS, "--landmark-drift", "0.5"),
        *("--filter-pixel-sigma", "1"),
    ),
    "landmarks_1px": (*LANDMARKS, "--filter-pixel-sigma", "1"),
    "landmarks_x2_1px": (*LANDMARKS, "--filter-pixel-sigma", "1", "--filter-imu-noise-scale", "2"),
}


def tracks_path(name: str, variant: str, out: Path) -> Path:
    return out / "tracks" / variant / name / "tracks.csv"


def make_tracks(seq: Sequence, variant: str, out: Path) -> None:
    tracks = tracks_path(seq.name, variant, out)
    if tracks.exists():
        return
    tracks.parent.mkdir(parents=True, exist_ok=True)
    if variant in OPENVIO:
        openvio_tracks.export_with(seq, OPENVIO[variant], tracks)
        return
    partial = tracks.parent / "partial"
    command = [
        tool("tracker_eval"),
        "tracks",
        *seq.cam,
        *basalt_flow_args(grid_px(seq)),
        *OURS[variant],
        "--out",
        partial,
    ]
    run(command, log=tracks.parent / "run.log")
    (partial / "tracks.csv").rename(tracks)


def filter_setting(variant: str, mode: str, out: Path) -> Setting:
    return Setting(f"{variant}_{mode}", (*MODES[mode], "--tracks", str(tracks_path("{sequence}", variant, out))))


def ratio_table(table: Table, variants: list[str], references: dict[str, str]) -> str:
    """Median ATE over that of the mode's reference setting, geometric mean over the sequences."""
    lines = ["| Tracks | " + " | ".join(references) + " |", "| --- |" + " ---: |" * len(references)]
    for variant in variants:
        cells = []
        for mode, reference_key in references.items():
            runs, reference = table[f"{variant}_{mode}"], table[reference_key]
            common = [n for n in runs if n in reference]
            ratio = geometric_mean([runs[n].median_m / reference[n].median_m for n in common])
            cells.append(f"{ratio:.2f}x, {sum(runs[n].lost for n in common)} lost")
        lines.append(f"| {variant} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=("euroc", "tumvi", "uzh"), default="euroc")
    ap.add_argument("--sequences", nargs="+", default=HARD_VICON, help='parts of the names to run, "" for all')
    ap.add_argument("--variants", nargs="+", choices=[*OURS, *OPENVIO], default=[*OURS, *OPENVIO])
    ap.add_argument("--modes", nargs="+", choices=list(MODES), default=["today", "fej", "landmarks"])
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out", default="stage3_tracker_study", help="gate_out subdirectory")
    args = ap.parse_args()
    variants = list(dict.fromkeys([REFERENCE, *args.variants]))
    if args.dataset not in openvio_tracks.DATASETS and set(variants) & set(OPENVIO):
        ap.error(f"OpenVIO's tracks exist for {openvio_tracks.DATASETS} only")
    out = gate_out(args.out)
    seqs = sequences.matching(dataset_sequences(args.dataset), args.sequences)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        jobs = [ex.submit(make_tracks, seq, variant, out) for seq in seqs for variant in variants]
    for finished in jobs:
        finished.result()
    settings = [filter_setting(variant, mode, out) for variant in variants for mode in args.modes]
    table, failed = run_table(seqs, settings, args.workers, out)
    report = GateReport("Stage 3 study: parts of the front end")
    report.check("runs failed", failed, "<=", 0)
    status = report.finish(out)
    tracks = {v: {seq.name: tracks_path(seq.name, v, out) for seq in seqs} for v in variants}
    per_sequence = [ate_table({k: table[k] for v in variants if (k := f"{v}_{mode}")}) for mode in args.modes]
    same_mode = ratio_table(table, variants, {mode: f"{REFERENCE}_{mode}" for mode in args.modes})
    first_mode = ratio_table(table, variants, {mode: f"{REFERENCE}_{args.modes[0]}" for mode in args.modes})
    ratios = f"Over ours, same mode\n\n{same_mode}\n\nOver ours, {args.modes[0]}\n\n{first_mode}"
    text = "\n\n".join([ratios, openvio_tracks.track_table(tracks), *per_sequence])
    with open(out / "report.md", "a") as f:
        f.write(f"\n{text}\n")
    print(text)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
