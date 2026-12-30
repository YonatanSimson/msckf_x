"""Cuts a run into short stretches: the conditions of each, and how much yaw, scale and position drifted in it.

The conditions come from the ground truth, so they are the same for every system. The surviving features are of our
tracks.
Our filter's claimed yaw drift is the growth of its yaw variance over the stretch, which holds for as long as the error
grows independently of what it was. Shrinking variance counts as no claimed drift.
"""

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from msckf_gates.common import fnum
from msckf_gates.drift import MIN_SPREAD_M, relative_size, yaw_errors
from start_metrics import Poses, covered

MIN_COVERED = 0.8  # of the images in a stretch, with ground truth

Row = dict[str, str]


@dataclass(frozen=True)
class Stretch:
    cell: int  # place on the time grid
    turn_dps: float  # mean turn rate
    speed_mps: float  # mean
    yaw_deg: float  # signed change of the yaw error
    position_m: float  # error of the displacement, the yaw aligned at the start
    scale_pct: float  # signed error of the size; NaN when it hardly moved
    survival: float = math.nan  # mean share of the features that reach the next image
    claimed_yaw_deg: float = math.nan


def motion(true: Poses) -> tuple[float, float]:
    """Mean turn rate, deg/s, and speed, m/s."""
    duration = true.t[-1] - true.t[0]
    turned = np.sum((true.R[:-1].inv() * true.R[1:]).magnitude())
    travelled = np.sum(np.linalg.norm(np.diff(true.p, axis=0), axis=1))
    return math.degrees(float(turned)) / duration, float(travelled) / duration


def displacement_error(est: Poses, true: Poses, yaw: float) -> float:
    c, s = math.cos(yaw), math.sin(yaw)
    to_estimate = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return float(np.linalg.norm((est.p[-1] - est.p[0]) - to_estimate @ (true.p[-1] - true.p[0])))


def measure(cell: int, est: Poses, true: Poses) -> Stretch:
    yaw = yaw_errors(est.R, true.R)
    turn, speed = motion(true)
    spread = math.sqrt(float(np.mean(np.sum((true.p - true.p.mean(axis=0)) ** 2, axis=1))))
    scale = 100.0 * (relative_size(est.p, true.p) - 1.0) if spread >= MIN_SPREAD_M else math.nan
    return Stretch(
        cell,
        turn,
        speed,
        math.degrees(float(yaw[-1] - yaw[0])),
        displacement_error(est, true, float(yaw[0])),
        scale,
    )


def stretches(est: Poses, truth: Poses, seconds: float) -> list[Stretch]:
    """On a time grid all systems share, without those that the run or the ground truth covers only partly."""
    known = covered(truth, est.t)
    cell = np.floor(est.t / seconds).astype(int)
    found = []
    for k in np.unique(cell):
        inside = cell == k
        keep = inside & known
        t = est.t[keep]
        if np.sum(keep) < max(3, MIN_COVERED * np.sum(inside)) or t[-1] - t[0] < MIN_COVERED * seconds:
            continue
        found.append(measure(int(k), Poses(t, est.p[keep], est.R[keep]), truth.at(t)))
    return found


def yaw_sigma_deg(frame: Row) -> float:
    error, nees = fnum(frame["yaw_err_deg"]), fnum(frame["nees_yaw"])
    return abs(error) / math.sqrt(nees) if nees > 0 else math.nan


@dataclass(frozen=True)
class FilterLog:
    """What our filter records at each image."""

    t: np.ndarray
    yaw_sigma_deg: np.ndarray

    def claimed_yaw_deg(self, cell: int, seconds: float) -> float:
        """The claimed yaw drift; NaN where the sigma is not known."""
        sigma = self.yaw_sigma_deg[np.floor(self.t / seconds) == cell]
        sigma = sigma[np.isfinite(sigma)]
        return math.sqrt(max(0.0, sigma[-1] ** 2 - sigma[0] ** 2)) if len(sigma) else math.nan


def read_log(frames: list[Row]) -> FilterLog:
    columns = [(fnum(f["t"]), yaw_sigma_deg(f)) for f in frames]
    return FilterLog(*np.array(columns).T)


@dataclass(frozen=True)
class Survival:
    """The share of an image's features that the next image still has."""

    t: np.ndarray
    share: np.ndarray

    def during(self, cell: int, seconds: float) -> float:
        inside = np.floor(self.t / seconds) == cell
        return float(np.mean(self.share[inside])) if inside.any() else math.nan


def survival(tracks_csv: Path) -> Survival:
    with tracks_csv.open() as f:
        header = f.readline().strip().split(",")
        columns = [header.index(name) for name in ("t_ns", "track")]
        rows = np.loadtxt(f, delimiter=",", usecols=columns, dtype=np.int64)
    times, first = np.unique(rows[:, 0], return_index=True)
    images = [set(ids.tolist()) for ids in np.split(rows[:, 1], first[1:])]
    share = [len(a & b) / len(a) for a, b in zip(images, images[1:])]
    return Survival(times[:-1] * 1e-9, np.array(share))
