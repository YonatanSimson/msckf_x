"""How dark the images of each recording are: percentiles of the images' median brightness (0 to 255), and the share of
them that the tracker takes for dark.

Usage:
    ~/.venv/msckf/bin/python image_brightness.py CAMERA_DIR ... [--images 200] [--dark-below 15] [--bright-above 30]

CAMERA_DIR: an EuRoC camera folder with data/*.png. Used to choose the limits of the tracker's dark pattern.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple, TypeVar

import cv2
import numpy as np

PERCENTILES = (0, 5, 50, 95, 100)
Item = TypeVar("Item")


class Limits(NamedTuple):
    """Of --dark-below and --bright-above."""

    dark_below: float
    bright_above: float


LIMITS = Limits(dark_below=15.0, bright_above=30.0)  # as NIGHT_PATCH


def median_brightness(path: Path) -> float:
    """Of an image file, 0 to 255 in whole numbers as in the tracker, also for 16-bit ones."""
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise RuntimeError(f"cannot read {path}")
    return float(np.rint(np.median(image) / (256.0 if image.dtype == np.uint16 else 1.0)))


def spread_evenly(paths: list[Item], count: int) -> list[Item]:
    """At most count of the paths, evenly over the recording."""
    if len(paths) <= count:
        return paths
    return [paths[i] for i in np.linspace(0, len(paths) - 1, count).astype(int)]


def dark_images(brightness: list[float], limits: Limits) -> np.ndarray:
    """Whether each image counts as dark, as DarknessSwitch sees it: between the limits nothing changes."""
    dark, out = False, []
    for b in brightness:
        dark = b < limits.dark_below or (dark and b <= limits.bright_above)
        out.append(dark)
    return np.array(out)


def row(camera: Path, images: int, limits: Limits) -> str:
    """A recording's line of the table."""
    paths = spread_evenly(sorted((camera / "data").iterdir()), images)
    with ThreadPoolExecutor(4) as pool:
        brightness = list(pool.map(median_brightness, paths))
    values = np.percentile(brightness, PERCENTILES)
    name = next(p for p in reversed(camera.parts) if p not in ("mav0", "fisheye", camera.name))
    share = 100 * dark_images(brightness, limits).mean()
    return f"| {name} | " + " | ".join(f"{v:.0f}" for v in values) + f" | {share:.0f} % |"


def main() -> None:
    """Prints the table."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cameras", nargs="+", type=Path)
    ap.add_argument("--images", type=int, default=200, help="images per recording")
    ap.add_argument("--dark-below", type=float, default=LIMITS.dark_below)
    ap.add_argument("--bright-above", type=float, default=LIMITS.bright_above)
    args = ap.parse_args()
    limits = Limits(args.dark_below, args.bright_above)
    print("| recording | darkest | 5 % | median | 95 % | brightest | dark |\n|---|" + "---:|" * (len(PERCENTILES) + 1))
    for camera in args.cameras:
        print(row(camera, args.images, limits), flush=True)


if __name__ == "__main__":
    main()
