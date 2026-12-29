#!/usr/bin/env python3
"""Where along a EuRoC sequence the tracks drift: per window and tracks file, features and drift from the epipolar line.

  python drift_by_time.py --euroc SEQUENCE_DIR TRACKS.csv [TRACKS.csv...] [--window 5] [--ages 10 20]

Per window and file: observations per image of features whose age in images is in the range --ages, their median
distance from the epipolar line of the ground-truth poses in px, and the share above 3 px. Times count from the first
ground-truth pose; drift_timeline.py counts from the first estimate.
"""

import argparse
from pathlib import Path

import numpy as np

from first_update_check import camera_poses, load_camera
from msckf_gates.track_quality import drift_per_observation, load_tracks, within_truth

FAR_PX = 3.0


def window_scores(tracks_csv: Path, euroc: Path, window_s: float, ages: tuple[int, int]) -> dict[float, str]:
    """A table cell by the window's start, in s since the first ground-truth pose."""
    camera = load_camera(euroc)
    times, tracks = load_tracks(tracks_csv)
    truth = np.loadtxt(euroc / "mav0/state_groundtruth_estimate0/data.csv", delimiter=",", usecols=0, dtype=np.int64)
    tracks = within_truth(tracks, times, (int(truth[0]), int(truth[-1])))
    age, drift, image = drift_per_observation(tracks, camera, camera_poses(euroc, camera, np.minimum(times, truth[-1])))
    chosen = (age >= ages[0]) & (age <= ages[1])
    window = ((times[image[chosen]] - truth[0]) * 1e-9 // window_s).astype(int)
    cells = {}
    for w in np.unique(window):
        far = drift[chosen][window == w]
        images = len(np.unique(image[chosen][window == w]))
        cells[w * window_s] = f"{len(far) / images:.0f} / {np.median(far):.2f} / {np.mean(far > FAR_PX):.0%}"
    return cells


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--euroc", type=Path, required=True)
    ap.add_argument("tracks", type=Path, nargs="+")
    ap.add_argument("--window", type=float, default=5.0, help="s")
    ap.add_argument("--ages", type=int, nargs=2, default=(10, 20), help="images")
    args = ap.parse_args()
    columns = [window_scores(path, args.euroc, args.window, tuple(args.ages)) for path in args.tracks]
    print("| Window start | " + " | ".join(str(path.parent.parent.name) for path in args.tracks) + " |")
    print("| --- |" + " ---: |" * len(columns))
    for start in sorted(set().union(*columns)):
        print(f"| {start:.1f} | " + " | ".join(column.get(start, "-") for column in columns) + " |")


if __name__ == "__main__":
    main()
