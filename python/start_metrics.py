"""Scores the first seconds of a trajectory against ground truth: how good a
system's start is, from its poses alone, so that every system is measured the
same way."""

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

SPAN_S = 10.0  # of the trajectory scored
VELOCITY_STEP_S = 0.25
TILT_SPAN_S = 1.0
MAX_GT_GAP_S = 0.1
MAX_GT_DELAY_S = 1.0  # by which the ground truth may begin after the trajectory
MIN_COVERED = 0.9  # of the span's poses with ground truth
MIN_SPREAD_M = 0.3  # RMS distance from the mean position below which scale is not measured


@dataclass(frozen=True)
class Poses:
    t: np.ndarray  # s, increasing
    p: np.ndarray  # n x 3, global
    R: Rotation  # IMU to global

    def between(self, start: float, end: float) -> "Poses":
        keep = (self.t >= start) & (self.t <= end)
        return Poses(self.t[keep], self.p[keep], self.R[keep])

    def at(self, t: np.ndarray) -> "Poses":
        """Interpolated; t inside the poses' time."""
        p = np.column_stack([np.interp(t, self.t, self.p[:, k]) for k in range(3)])
        return Poses(t, p, Slerp(self.t, self.R)(t))


@dataclass(frozen=True)
class StartScore:
    ate_m: float  # over the span, position and yaw aligned
    tilt_deg: float  # RMS over the first TILT_SPAN_S
    velocity_mps: float  # IMU-frame velocity error over the first VELOCITY_STEP_S
    scale_error: float  # |scale - 1| over the span; NaN when it hardly moved


def read_tum(path: Path) -> Poses:
    lines = [line for line in path.read_text().splitlines() if line.strip() and not line.startswith("#")]
    if not lines:
        raise ValueError(f"no poses in {path}")
    rows = np.loadtxt(lines, ndmin=2)
    return Poses(rows[:, 0], rows[:, 1:4], Rotation.from_quat(rows[:, 4:8]))


def read_euroc_poses(path: Path) -> Poses:
    rows = np.loadtxt(path, delimiter=",", comments="#", usecols=range(8), ndmin=2)
    return Poses(rows[:, 0] * 1e-9, rows[:, 1:4], Rotation.from_quat(rows[:, [5, 6, 7, 4]]))


def covered(truth: Poses, t: np.ndarray) -> np.ndarray:
    """Which times lie between two ground-truth poses at most MAX_GT_GAP_S apart."""
    inside = (t >= truth.t[0]) & (t <= truth.t[-1])
    after = np.clip(np.searchsorted(truth.t, t, side="right"), 1, len(truth.t) - 1)
    return inside & (truth.t[after] - truth.t[after - 1] <= MAX_GT_GAP_S + 1e-6)


def aligned_error(est: np.ndarray, truth: np.ndarray) -> float:
    """RMS position error after the best yaw and translation."""
    a, b = est - est.mean(axis=0), truth - truth.mean(axis=0)
    yaw = math.atan2(np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]), np.sum(a[:, :2] * b[:, :2]))
    return float(np.sqrt(np.mean(np.sum((Rotation.from_euler("z", yaw).apply(a) - b) ** 2, axis=1))))


def scale_error(est: np.ndarray, truth: np.ndarray) -> float:
    spread = [float(np.sqrt(np.mean(np.sum((p - p.mean(axis=0)) ** 2, axis=1)))) for p in (est, truth)]
    return abs(spread[0] / spread[1] - 1.0) if spread[1] >= MIN_SPREAD_M else math.nan


def tilts_deg(est: Rotation, truth: Rotation) -> np.ndarray:
    """Angle between the gravity directions the two attitudes give in the IMU frame."""
    down_est, down_true = est.inv().apply([0.0, 0.0, 1.0]), truth.inv().apply([0.0, 0.0, 1.0])
    cross = np.linalg.norm(np.cross(down_est, down_true), axis=1)
    return np.degrees(np.arctan2(cross, np.sum(down_est * down_true, axis=1)))


def first_velocity(poses: Poses) -> np.ndarray:
    """Mean velocity over the first VELOCITY_STEP_S, in the first IMU frame."""
    end = poses.at(np.array([poses.t[0] + VELOCITY_STEP_S])).p[0]
    return poses.R[0].inv().apply(end - poses.p[0]) / VELOCITY_STEP_S


def stopped_early(est: Poses) -> bool:
    """Whether the trajectory ends within its first seconds, as a diverged one does."""
    return bool(est.t[-1] - est.t[0] < MIN_COVERED * SPAN_S)


def score_start(est: Poses, truth: Poses) -> StartScore | None:
    """Scores the first SPAN_S of est with ground truth; None if est or the ground truth does not cover them."""
    begin = max(est.t[0], truth.t[0])
    if begin > min(est.t[0] + MAX_GT_DELAY_S, est.t[-1]):
        return None
    first = est.between(begin, begin + SPAN_S)
    known = covered(truth, first.t)
    if first.t[-1] - first.t[0] < MIN_COVERED * SPAN_S or not known[0] or np.mean(known) < MIN_COVERED:
        return None
    first = Poses(first.t[known], first.p[known], first.R[known])
    true = truth.at(first.t)
    early = first.t <= first.t[0] + TILT_SPAN_S
    return StartScore(
        ate_m=aligned_error(first.p, true.p),
        tilt_deg=float(np.sqrt(np.mean(tilts_deg(first.R[early], true.R[early]) ** 2))),
        velocity_mps=float(np.linalg.norm(first_velocity(first) - first_velocity(true))),
        scale_error=scale_error(first.p, true.p),
    )
