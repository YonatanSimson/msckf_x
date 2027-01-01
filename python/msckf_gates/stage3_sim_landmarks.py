"""Study: which landmarks make the filter too sure on the simulated cart?

The cart drives straight, so points near the line of travel show little
parallax. This runs the defaults (a) without the points within some angle of
that line, (b) without the points that travel moved little in the image,
always or only on straights, those that moved most first, and (c) with fewer
landmarks, as a control.
Per setting: the position error, its NEES (3 is right) and the landmarks held.
For the defaults also the landmarks' own error and claim, as seen from the
device, by angle to the line of travel. Reported, no pass or fail.
"""

import argparse
import itertools
import shlex
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from msckf_gates.common import DEFAULT_FILTER, TRAVEL_CONE_DEG, gate_out, nees_band, read_csv, run, tool
from msckf_gates.stage3_sim import DEFAULTS, START, load, overconfident_from

ON_STRAIGHTS = ("--landmark-max-bend", "0.02")  # over a window of 0.5 m: a radius above 3 m
MOST_MOVED_20 = ("--landmarks", "20", "--landmark-min-motion", "0")
MOST_MOVED_30 = ("--landmarks", "30", "--landmark-min-motion", "0")
SETTINGS: dict[str, tuple[str, ...]] = {
    DEFAULTS: (),
    "straight state, ignore 20 deg": ("--travel-cone", str(TRAVEL_CONE_DEG)),
    "beyond 10 deg": ("--landmark-min-angle", "10"),
    "beyond 20 deg": ("--landmark-min-angle", "20"),
    "beyond 30 deg": ("--landmark-min-angle", "30"),
    "beyond 40 deg": ("--landmark-min-angle", "40"),
    "moved 5 px": ("--landmark-min-motion", "5"),
    "moved 10 px": ("--landmark-min-motion", "10"),
    "moved 20 px": ("--landmark-min-motion", "20"),
    "moved 40 px": ("--landmark-min-motion", "40"),
    "moved 10 px on straights": ("--landmark-min-motion", "10", *ON_STRAIGHTS),
    "moved 20 px on straights": ("--landmark-min-motion", "20", *ON_STRAIGHTS),
    "20 landmarks": ("--landmarks", "20"),
    "20 that moved most": MOST_MOVED_20,
    "30 that moved most": MOST_MOVED_30,
    "20 that moved most on straights": (*MOST_MOVED_20, *ON_STRAIGHTS),
    "20 that moved most beyond 20 deg": (*MOST_MOVED_20, "--landmark-min-angle", "20"),
    "20 that moved most beyond 30 deg": (*MOST_MOVED_20, "--landmark-min-angle", "30"),
    "straight state, ignore 30 deg": ("--travel-cone", "30"),
    "straight state, no landmarks in 20 deg": ("--travel-cone-landmarks", "20"),
    "straight state, no landmarks in 30 deg": ("--travel-cone-landmarks", "30"),
    "straight state, ignore 20 deg, 30 that moved most": (*MOST_MOVED_30, "--travel-cone", "20"),
    "no landmarks, no FEJ": ("--landmarks", "0", "--no-fej"),
    "10 landmarks": ("--landmarks", "10"),
}
STARTS: dict[str, tuple[str, ...]] = {
    "rest": START["cart"],
    "moving": ("--estimated-start", "--start-time", "8"),  # at full speed; finds out by itself that it moves
}
CAMERAS: dict[str, tuple[str, ...]] = {"front": (), "rear": ("--rear-camera",)}  # rear: as when reversing
# The cart's own camera is the 150 degree fisheye. It sees more of the scene; the lower density gives both about 420
# points an image. At half the noise 1080p stands for 4K tracked to 1 px.
LENSES: dict[str, tuple[str, ...]] = {
    "euroc": ("--camera", "euroc"),
    "fisheye150": ("--landmark-density", "0.73"),
    "fisheye150_half_px": ("--landmark-density", "0.73", "--pixel-noise", "0.5"),
}
DURATION_S: dict[str, float] = {"cart": 60.0, "survey": 662.0}  # survey: 21 passes over 20 m x 20 m
RUNS_PER_PART = {"cart": 5, "survey": 1}
STRAIGHT_S = (3.0, 19.0)  # after the start: moving, landmarks in the state, no stop yet
ANGLE_EDGES_DEG = (0, 10, 20, 30, 45, 90)


def sim_command(args: argparse.Namespace, setting: str, first: int) -> list[object]:
    """One part of a setting, from run `first` on."""
    runs = min(RUNS_PER_PART[args.scenario], args.runs - first + 1)
    duration = args.duration or DURATION_S[args.scenario]
    cmd = [
        tool("msckf_sim_eval"),
        "--scenario",
        args.scenario,
        *STARTS[args.start],
        *DEFAULT_FILTER,
        *SETTINGS[setting],
    ]
    cmd += ["--runs", runs, "--first-run", first, "--duration", duration, "--landmark-stats"]
    return [*cmd, *CAMERAS[args.camera], *LENSES[args.lens]]


def finished(folder: Path, cmd: list[object]) -> bool:
    """Whether an earlier run left results of this very command."""
    log = folder / "run.log"
    if not (folder / "epochs.csv").exists() or not log.exists():
        return False
    with log.open() as lines:
        return lines.readline().rstrip("\n") == "$ " + shlex.join(str(c) for c in cmd)


def simulate(args: argparse.Namespace, out: Path) -> dict[str, list[Path]]:
    """Runs the chosen settings in parts; returns the folders of all, the others from an earlier run."""
    parts: dict[str, list[Path]] = {name: [] for name in SETTINGS}
    first_runs = range(1, args.runs + 1, RUNS_PER_PART[args.scenario])
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        jobs = []
        for name, first in itertools.product(SETTINGS, first_runs):
            folder = out / name.replace(" ", "_") / f"from_{first}"
            cmd = [*sim_command(args, name, first), "--out", folder]
            if name in args.only or finished(folder, cmd):
                parts[name].append(folder)
            if name in args.only:
                folder.mkdir(parents=True, exist_ok=True)
                jobs.append(executor.submit(run, cmd, folder / "run.log"))
        for job in jobs:
            job.result()
    return {name: folders for name, folders in parts.items() if folders}


def read_landmarks(folders: list[Path]) -> np.ndarray:
    """One row per landmark and second: run, time after the run's start, angle, range error, range sigma, NEES."""
    columns = ("run", "t", "angle_deg", "range_error", "range_sigma", "nees")
    starts: dict[str, float] = {}
    for row in itertools.chain.from_iterable(read_csv(folder / "epochs.csv") for folder in folders):
        starts.setdefault(row["run"], float(row["t"]))
    rows = [
        [float(r[c]) - (starts[r["run"]] if c == "t" else 0.0) for c in columns]
        for folder in folders
        for r in read_csv(folder / "landmarks.csv")
    ]
    return np.array(rows).reshape(-1, len(columns))


def on_straight(table: np.ndarray) -> np.ndarray:
    return table[(table[:, 1] >= STRAIGHT_S[0]) & (table[:, 1] <= STRAIGHT_S[1])]


def setting_row(name: str, folders: list[Path], runs: int) -> str:
    col, count = load([folder / "epochs.csv" for folder in folders], runs)
    t = col("t")[0] - col("t")[0, 0]
    error, nees = col("pos_err_m"), col("nees_pos").mean(axis=0)
    straight = (t >= STRAIGHT_S[0]) & (t <= STRAIGHT_S[1])
    held = len(on_straight(read_landmarks(folders))) / (count * (STRAIGHT_S[1] - STRAIGHT_S[0]))
    onset = overconfident_from(t, nees, nees_band(count, 3)[1])
    final = error[:, -1]
    return (
        f"| {name} | {held:.0f} | {np.sqrt(np.mean(final**2)):.2f} | {np.median(final):.2f} | {final.max():.2f} | "
        f"{nees[straight].mean():.1f} | {nees.mean():.1f} | {onset:.1f} |"
    )


def angle_rows(table: np.ndarray) -> list[str]:
    """Mean NEES and range error over its claim, by angle to the line of travel."""
    rows = []
    for low, high in itertools.pairwise(ANGLE_EDGES_DEG):
        band = table[(table[:, 2] >= low) & (table[:, 2] < high)]
        if not len(band):
            continue
        ratio = np.sqrt(np.mean((band[:, 3] / band[:, 4]) ** 2))
        claim = 1e2 * np.median(band[:, 4])
        rows.append(f"| {low}-{high} | {len(band)} | {band[:, 5].mean():.1f} | {ratio:.2f} | {claim:.1f} |")
    return rows


def report(parts: dict[str, list[Path]], runs: int, view: str) -> str:
    own_errors = angle_rows(on_straight(read_landmarks(parts[DEFAULTS]))) if DEFAULTS in parts else ["not run"]
    return "\n".join(
        [
            f"# Landmarks in simulation: {view}, {runs} runs",
            "",
            "NEES: of the position, 3 is right. Held: landmarks in the state on the straight, at a time.",
            "",
            "| Landmarks | Held | RMSE (m) | Median | Worst | NEES straight | NEES all | Too sure from (s) |",
            "|---|" + "---:|" * 7,
            *(setting_row(name, folders, runs) for name, folders in parts.items()),
            "",
            "The landmarks' own error with the defaults, on the straight:",
            "",
            "| Angle to travel (deg) | Samples | NEES | Range error / claim | Claim (%) |",
            "|---|" + "---:|" * 4,
            *own_errors,
            "",
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--scenario", choices=DURATION_S, default="cart")
    parser.add_argument("--duration", type=float, help="s; default: 60 for the cart, 662 for the survey")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--only", nargs="+", choices=SETTINGS, default=list(SETTINGS), help="reuse the other runs")
    parser.add_argument("--start", choices=STARTS, default="rest")
    parser.add_argument("--lens", choices=LENSES, default="fisheye150")
    parser.add_argument("--camera", choices=CAMERAS, default="front")
    parser.add_argument(
        "--out", help="gate_out subdirectory; default: stage3_sim_landmarks, with what differs from the first study"
    )
    args = parser.parse_args()

    changed = [
        f"_{c}"
        for c in (args.scenario, args.start, args.camera, args.lens)
        if c not in ("cart", "rest", "front", "euroc")
    ]
    out = gate_out(args.out or "stage3_sim_landmarks" + "".join(changed))
    parts = simulate(args, out)
    text = report(parts, args.runs, f"{args.scenario}, start: {args.start}, {args.camera} camera, {args.lens} lens")
    (out / "report.md").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
