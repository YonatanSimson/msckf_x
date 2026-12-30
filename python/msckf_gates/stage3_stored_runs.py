"""Medians of the varied runs a study left on disk, without running the filter.

A long study can so be run in parts and compared at the end. Ratios are to the first setting, geometric means over the
sequences both have; a sequence counts when all of its varied runs are there. It does not check how old the runs are.

  python -m msckf_gates.stage3_stored_runs --runs DIR --settings ours_landmarks ours_landmarks_travel1 [--dataset euroc]
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from msckf_gates.sequences import Sequence
from msckf_gates.stage3_noise_study import dataset_sequences, geometric_mean, scored
from msckf_gates.stage3_repeat_study import VARIATIONS, Repeats, Table, ate_table, repeats_of


def run_dirs(runs: Path, seq: Sequence, label: str) -> list[Path]:
    """The varied runs of a sequence, empty unless all have an estimate."""
    dirs = [runs / f"{seq.name}_{label}_{v:g}" for v in VARIATIONS]
    return dirs if all((d / "est.txt").exists() and (d / "run.csv").exists() for d in dirs) else []


def stored_repeats(runs: Path, seq: Sequence, label: str) -> Repeats | None:
    dirs = run_dirs(runs, seq, label)
    try:
        return repeats_of([scored(seq, d) for d in dirs], dirs) if dirs else None
    except RuntimeError as e:
        print(f"{seq.name} {label}: FAILED ({e})")
        return None


def stored_table(runs: Path, seqs: list[Sequence], labels: list[str]) -> Table:
    jobs = [(label, seq) for label in labels for seq in seqs]
    with ThreadPoolExecutor(max_workers=6) as ex:
        found = list(ex.map(lambda job: stored_repeats(runs, job[1], job[0]), jobs))
    table: Table = {label: {} for label in labels}
    for (label, seq), repeats in zip(jobs, found):
        if repeats is not None:
            table[label][seq.name] = repeats
    return table


def ratio_lines(table: Table) -> str:
    first = next(iter(table.values()))
    lines = ["| Setting | ATE over the first | Better on | Runs lost |", "| --- | ---: | ---: | ---: |"]
    for label, runs in table.items():
        ratios = [runs[n].median_m / first[n].median_m for n in runs if n in first]
        lost = sum(r.lost for r in runs.values())
        mean = f"{geometric_mean(ratios):.3f}x" if ratios else "none"
        lines.append(f"| {label} | {mean} | {sum(r < 1 for r in ratios)} of {len(ratios)} | {lost} |")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--settings", nargs="+", required=True)
    ap.add_argument("--dataset", choices=("euroc", "tumvi", "uzh"), default="euroc")
    args = ap.parse_args()
    table = stored_table(args.runs, dataset_sequences(args.dataset), args.settings)
    print(f"{ratio_lines(table)}\n\n{ate_table(table)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
