"""Stage 3 study: does a later start make the whole trajectory more accurate?

The filter starts at the first state the initialization accepts, often within
a second and assuming zero velocity. Hides the first seconds of the tracks, so
that the start comes later, and scores each run twice: whole (what a user gets,
but a late start is spared the first seconds) and over the time every start
covers. Only a gain in the second is a better filter.

  python -m msckf_gates.stage3_delay_study [--datasets tumvi euroc ...] [--delays 1 2 3 5]
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from msckf_gates import sequences
from msckf_gates.common import FEJ_ONLY, GateReport, gate_out, read_csv
from msckf_gates.comparison import TABLE_NOTE, Comparison, System, clear_run, common_span_row
from msckf_gates.sequences import Sequence
from msckf_gates.stage3_noise_study import PRESENT, Setting, dataset_sequences, run_setting, study_parser


def delayed_tracks(seq: Sequence, delay_s: float, out: Path) -> Path:
    """The sequence's tracks without the images of its first delay_s seconds."""
    header, *rows = sequences.tracks_csv(seq).read_text().splitlines()
    first_ns = int(rows[0].split(",")[1]) + round(delay_s * 1e9)
    path = out / "tracks" / f"{seq.name}_{delay_s:g}s.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join([header, *(r for r in rows if int(r.split(",")[1]) >= first_ns)]) + "\n")
    return path


def label_of(delay_s: float) -> str:
    return f"delay_{delay_s:g}s" if delay_s else PRESENT.label


def run_delay(job: tuple[Sequence, float], options: list[str], out: Path) -> bool:
    """False (logged) if a tool failed."""
    seq, delay_s = job
    clear_run(out / f"{seq.name}_{label_of(delay_s)}", ["est.txt", "run.csv", "frames.csv"])
    tracks = delayed_tracks(seq, delay_s, out)
    done = run_setting(seq, Setting(label_of(delay_s), ("--tracks", str(tracks))), options, out)
    tracks.unlink()
    return done is not None


def start_cell(run_csv: Path, first_s: float) -> str:
    if not run_csv.exists():
        return "failed"
    run = read_csv(run_csv)[0]
    return f"{float(run['t_init']) - first_s:.1f} {run['init']}"


def start_table(seqs: list[Sequence], delays: list[float], out: Path) -> str:
    """Seconds from the first image to each start, and its kind."""
    lines = ["| Sequence | " + " | ".join(map(label_of, delays)) + " |", "| --- |" + " --- |" * len(delays)]
    for seq in seqs:
        with open(sequences.tracks_csv(seq)) as f:
            first_s = int(f.readlines(200)[1].split(",")[1]) * 1e-9
        cells = [start_cell(out / f"{seq.name}_{label_of(d)}" / "run.csv", first_s) for d in delays]
        lines.append(f"| {seq.name} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = study_parser(__doc__)
    ap.set_defaults(datasets=["tumvi"])
    ap.add_argument("--delays", type=float, nargs="+", default=[1.0, 2.0, 3.0, 5.0], help="s, besides none")
    ap.add_argument("--out", default="stage3_delay_study", help="gate_out subdirectory")
    args = ap.parse_args()
    out, delays = gate_out(args.out), [0.0, *args.delays]
    options = [*FEJ_ONLY] if args.fej else ["--no-fej"]
    seqs = [s for name in args.datasets for s in dataset_sequences(name)]
    systems = [System(label_of(d), out, f"_{label_of(d)}") for d in delays]
    with ThreadPoolExecutor(args.workers) as ex:
        for tracking in sequences.submit_tracking(ex, seqs):
            tracking.result()
        done = list(ex.map(lambda job: run_delay(job, options, out), [(s, d) for s in seqs for d in delays]))
        shared = list(ex.map(lambda s: common_span_row(systems, s, out / "common_span"), seqs))
    report = GateReport("Stage 3 study: a later start")
    report.check("runs failed", done.count(False), "<=", 0)
    labels = [s.label for s in systems]
    pairs = [(f"{labels[i]} / {labels[0]}", i, 0) for i in range(1, len(labels))]
    tables = [f"Starts, s after the first image\n\n{start_table(seqs, delays, out)}"]
    for title, rows in (("whole runs", [[s.ate(q) for s in systems] for q in seqs]), ("shared time", shared)):
        comparison = Comparison(seqs, labels, rows)
        comparison.note_ratios(report, [(f"{title}, {name}", a, b) for name, a, b in pairs])
        tables.append(f"{title.capitalize()}. {TABLE_NOTE}\n\n{comparison.table()}")
    status = report.finish(out)
    with open(out / "report.md", "a") as f:
        f.write("\n" + "\n".join(tables))
    print("\n".join(tables))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
