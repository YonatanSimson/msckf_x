"""Yaw drift and scale error of a trajectory over path segments: what monocular VIO cannot correct by itself.

The segments are 10 to 50 % of the ground truth's path, as in msckf_eval. The yaw drift is the change of the yaw error
between the two ends of a segment, so the heading the system started with cancels. It holds the attitude's jitter too,
which short segments show most: do not compare it between datasets. The scale error is that of the best similarity
alignment of a segment's positions, a constant error as well as a changing one. The scale drift is only the change: the
scale of the path's second half over that of its first, so a scale that grows steadily shows half of its growth.
"""

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from start_metrics import Poses, covered, read_euroc_poses, read_tum

SEGMENT_FRACTIONS = (0.1, 0.2, 0.3, 0.4, 0.5)
MAX_HOLE_S = 5.0  # between poses with ground truth; TUM-VI's mocap drops out for up to 3 s
STARTS = 100  # segments per length, evenly spread
TRAJECTORY_FILES = ("est.txt", "trajectory.tum")  # the second is visloc's
MIN_SPREAD_M = 0.3  # RMS distance from the mean position below which scale is not measured


@dataclass(frozen=True)
class Drift:
    yaw_deg_per_100m: float  # mean of the segments' absolute values
    scale_pct: float  # likewise; NaN when no segment spreads enough
    scale_change_pct: float  # absolute, between the halves of the path; NaN when a half does not spread enough


def yaw_errors(est: Rotation, truth: Rotation) -> np.ndarray:
    """Angles about the vertical from truth to estimate, rad, without jumps of a turn."""
    R = (est * truth.inv()).as_matrix()
    return np.unwrap(np.arctan2(R[:, 1, 0] - R[:, 0, 1], R[:, 0, 0] + R[:, 1, 1]))


def relative_size(est: np.ndarray, truth: np.ndarray) -> float:
    """Size of the estimate over that of the truth (Umeyama 1991, scale of the truth-to-estimate alignment)."""
    a, b = est - est.mean(axis=0), truth - truth.mean(axis=0)
    variance = float(np.mean(np.sum(b**2, axis=1)))
    if math.sqrt(variance) < MIN_SPREAD_M:
        return math.nan
    U, d, Vt = np.linalg.svd(a.T @ b / len(a))
    d[2] *= np.sign(np.linalg.det(U) * np.linalg.det(Vt))
    return float(np.sum(d)) / variance


def segments(path: np.ndarray, holes: np.ndarray) -> list[tuple[int, int]]:
    """First and last pose of each segment that spans no hole.

    path: travelled length at each pose. holes: how many holes of the ground truth lie before each pose.
    """
    pairs = []
    for length in path[-1] * np.array(SEGMENT_FRACTIONS):
        starts = np.unique(np.searchsorted(path, np.linspace(0.0, path[-1] - length, STARTS)))
        ends = np.searchsorted(path, path[starts] + length)
        pairs += [(int(i), int(j)) for i, j in zip(starts, ends) if j < len(path) and holes[i] == holes[j]]
    return pairs


def scale_change_pct(est: np.ndarray, truth: np.ndarray, path: np.ndarray) -> float:
    middle = int(np.searchsorted(path, path[-1] / 2.0))
    first, second = (relative_size(est[half], truth[half]) for half in (slice(middle), slice(middle, None)))
    return 100.0 * abs(second / first - 1.0)


def drift(est: Poses, truth: Poses) -> Drift:
    """Without values where the ground truth has holes: position drift across a hole would look like scale."""
    keep = covered(truth, est.t)
    if np.sum(keep) < 2:
        raise ValueError("the ground truth does not cover the trajectory")
    est = Poses(est.t[keep], est.p[keep], est.R[keep])
    true = truth.at(est.t)
    hole = np.diff(est.t) > MAX_HOLE_S
    steps = np.where(hole, 0.0, np.linalg.norm(np.diff(true.p, axis=0), axis=1))
    path, holes = np.concatenate([[0.0], np.cumsum(steps)]), np.concatenate([[0], np.cumsum(hole)])
    yaw = yaw_errors(est.R, true.R)
    pairs = segments(path, holes) if path[-1] > MIN_SPREAD_M else []
    turned = [abs(yaw[j] - yaw[i]) / (path[j] - path[i]) for i, j in pairs]
    sizes = np.array([relative_size(est.p[i : j + 1], true.p[i : j + 1]) for i, j in pairs])
    sizes = sizes[np.isfinite(sizes)]
    return Drift(
        100.0 * math.degrees(float(np.mean(turned))) if turned else math.nan,
        100.0 * float(np.mean(np.abs(sizes - 1.0))) if len(sizes) else math.nan,
        scale_change_pct(est.p, true.p, path) if len(sizes) and not hole.any() else math.nan,
    )


def drift_of_run(run_dir: Path, gt: Path, gt_delay_s: float) -> Drift:
    """gt_delay_s: what time_offset finds; a late ground truth looks like yaw drift in every turn."""
    est = next(f for name in TRAJECTORY_FILES if (f := run_dir / name).exists())
    truth = read_euroc_poses(gt)
    return drift(read_tum(est), Poses(truth.t - gt_delay_s, truth.p, truth.R))
