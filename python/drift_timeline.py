#!/usr/bin/env python3
"""Where along a run the drift builds up.

  python drift_timeline.py --gt GT.csv RUN_DIR [RUN_DIR...] [--window 5]

Per window: the ground-truth distance, features used per image and the share
of images without an update and with the zero-velocity update (first RUN_DIR), and per RUN_DIR (msckf_run
output) the error of the relative translation over the window, expressed in
the window's first pose. That error needs no alignment, so each window shows
only the drift created in it.
"""

import argparse
from pathlib import Path

import numpy as np

from msckf_gates.common import quat_to_R, read_csv

Trajectory = tuple[np.ndarray, np.ndarray]  # times (n), poses (n, 7): position, quaternion w x y z


def read_estimate(path: Path) -> Trajectory:
    rows = np.loadtxt(path)
    return rows[:, 0], rows[:, [1, 2, 3, 7, 4, 5, 6]]


def read_ground_truth(path: Path) -> Trajectory:
    rows = np.loadtxt(path, delimiter=",", comments="#", usecols=range(8))
    return rows[:, 0] * 1e-9, rows[:, 1:8]


def relative_translation(trajectory: Trajectory, start: float, end: float) -> np.ndarray:
    """Translation from start to end in the pose at start, at the nearest samples."""
    t, pose = trajectory
    first, last = (pose[np.argmin(np.abs(t - x))] for x in (start, end))
    return quat_to_R(first[3:]).T @ (last[:3] - first[:3])


def window_starts(gt: Trajectory, estimates: list[Trajectory], window: float) -> np.ndarray:
    """Start times covered by the ground truth and every estimate."""
    trajectories = [gt, *estimates]
    begin = max(t[0] for t, _ in trajectories)
    end = min(t[-1] for t, _ in trajectories)
    return np.arange(begin, end - window, window)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", type=Path, nargs="+")
    ap.add_argument("--gt", type=Path, required=True)
    ap.add_argument("--window", type=float, default=5.0, help="s")
    args = ap.parse_args()

    gt = read_ground_truth(args.gt)
    estimates = [read_estimate(d / "est.txt") for d in args.runs]
    frames = read_csv(args.runs[0] / "frames.csv")
    frame_times = np.array([float(r["t"]) for r in frames])
    used = np.array([int(r["used"]) for r in frames])
    held = np.array([r["zero_velocity"] == "1" for r in frames])
    starts = window_starts(gt, estimates, args.window)
    print(
        f"{'t':>6} {'dist m':>7} {'used':>5} {'no upd':>6} {'zupt':>5}  "
        + "  ".join(d.name[-28:].rjust(28) for d in args.runs)
    )
    for s in starts:
        truth = relative_translation(gt, s, s + args.window)
        window = (frame_times >= s) & (frame_times < s + args.window)
        inside = used[window]
        no_update = (inside == 0) & ~held[window]
        path = gt[1][(gt[0] >= s) & (gt[0] < s + args.window), :3]
        distance = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
        drifts = [np.linalg.norm(relative_translation(e, s, s + args.window) - truth) for e in estimates]
        updates = f"{inside.mean():5.1f} {no_update.mean():6.0%} {held[window].mean():5.0%}"
        print(f"{s - starts[0]:6.0f} {distance:7.2f} {updates}  "
              + "  ".join(f"{d:28.3f}" for d in drifts))  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
