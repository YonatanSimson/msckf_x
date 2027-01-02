#!/usr/bin/env python3
"""Share of points lost from image to image, in the dark and in the light. For the limits of the tracker's dark pattern.

    python python/dark_loss_share.py CAMERA_DIR FRAMES.csv [CAMERA_DIR FRAMES.csv ...]

CAMERA_DIR: an EuRoC camera folder with data/*.png. FRAMES.csv: of tracker_eval on the same images. The share is
averaged over about SMOOTH_IMAGES images, as in the tracker; the table has its percentiles.
"""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from image_brightness import LIMITS, dark_images, median_brightness, spread_evenly

SMOOTH_IMAGES = 20
PERCENTILES = (5, 50, 95)
LOSSES = ("lost_klt", "rejected_fb", "rejected_ransac")


def smoothed(shares: np.ndarray) -> np.ndarray:
    """Running average that forgets with each image, as the tracker's LossSwitch. Images without points do not count."""
    out, average, images = np.empty(len(shares)), 0.0, 0
    for i, share in enumerate(shares):
        if not np.isnan(share):
            images = min(images + 1, SMOOTH_IMAGES)
            average += (share - average) / images
        out[i] = average
    return out


def loss_shares(frames_csv: Path) -> np.ndarray:
    """By image; NaN where there was no point to lose."""
    with frames_csv.open() as f:
        rows = list(csv.DictReader(f))
    lost = np.array([sum(int(r[c]) for c in LOSSES) for r in rows], dtype=float)
    had = lost + np.array([int(r["tracked"]) for r in rows])
    shares: np.ndarray = np.divide(lost, had, out=np.full(len(rows), np.nan), where=had > 0)
    return shares


def rows(camera: Path, frames_csv: Path, images: int) -> list[str]:
    """A recording's lines of the table, for its dark and its light images."""
    paths = sorted((camera / "data").iterdir())
    shares = smoothed(loss_shares(frames_csv))
    if len(paths) != len(shares):
        raise RuntimeError(f"{camera} has {len(paths)} images, {frames_csv} {len(shares)}")
    chosen = spread_evenly(list(range(len(paths))), images)
    with ThreadPoolExecutor(4) as pool:
        dark = dark_images(list(pool.map(lambda i: median_brightness(paths[i]), chosen)), LIMITS)
    out = []
    for light, part in (("dark", dark), ("light", ~dark)):
        if part.any():
            values = np.percentile(shares[np.array(chosen)[part]], PERCENTILES)
            out.append(f"| {frames_csv.parent.name} | {light} | " + " | ".join(f"{v:.0%}" for v in values) + " |")
    return out


def main() -> None:
    """Prints the table."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("--images", type=int, default=1000, help="whose brightness is read, per recording")
    args = ap.parse_args()
    print("| tracks | light | " + " | ".join(f"{p} %" for p in PERCENTILES) + " |\n|---|---|" + "---:|" * 3)
    for camera, frames_csv in zip(args.paths[::2], args.paths[1::2], strict=True):
        print("\n".join(rows(camera, frames_csv, args.images)), flush=True)


if __name__ == "__main__":
    main()
