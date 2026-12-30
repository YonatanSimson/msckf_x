"""Splits a run's tilt error against its ground truth into constant offsets and the rest.

A ground truth can disagree with the IMU by constants that are not the filter's
error, but count as its tilt error:
  shift  its clock is off;
  world  its z axis is not vertical (mocap frame);
  body   its body frame is not the IMU's (marker or hand-eye calibration).
Compares the direction of gravity in the body frame, which yaw drift leaves
alone. For each run (msckf_run output directory and ground-truth CSV): the RMS
tilt error as it is, then with the shift, the world tilt and the body rotation
fitted one after the other; the
offsets printed are those of the last fit, with all of them. A fitted world tilt or body rotation can also absorb
a constant error of the filter: trust it when runs with other settings, or other
sequences of the same mocap room, give the same one. The jitter is the part of
the tilt error that changes from one image to the next (over sqrt 2: white noise
of that RMS). The reference can also be another run's est.txt, to see how much
two runs differ from each other.

  python python/attitude_offset.py RUN_DIR:GT_CSV_OR_EST_TXT...
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.spatial.transform import Rotation, Slerp

UP = np.array([0.0, 0.0, 1.0])
MAX_SHIFT_S = 0.03
MAX_GAP_S = 0.051  # between ground-truth samples: 20 Hz and the rounding of its times
ITERATIONS = 20


@dataclass(frozen=True)
class Attitudes:
    """Estimated gravity directions in the body frame, and the true attitude at any time."""

    t: np.ndarray
    up: np.ndarray
    truth: Slerp


@dataclass(frozen=True)
class Offsets:
    shift_s: float
    world_up: np.ndarray  # the true vertical in the ground truth's global frame
    body: Rotation  # from the ground truth's body frame to the IMU's


def load_reference(path: Path) -> tuple[np.ndarray, Rotation]:
    """Times and attitudes of a EuRoC ground-truth CSV or a TUM trajectory (.txt)."""
    if path.suffix == ".txt":
        tum = np.loadtxt(path)
        return tum[:, 0], Rotation.from_quat(tum[:, 4:8])
    gt = np.loadtxt(path, delimiter=",", comments="#", usecols=range(8))
    t, first = np.unique(gt[:, 0] * 1e-9, return_index=True)
    return t, Rotation.from_quat(gt[first][:, [5, 6, 7, 4]])


def covered(t: np.ndarray, t_reference: np.ndarray) -> np.ndarray:
    """Whether the reference has no gap around each time, whatever the shift."""
    first = np.searchsorted(t_reference, t - MAX_SHIFT_S) - 1
    last = np.searchsorted(t_reference, t + MAX_SHIFT_S)
    inside = (first >= 0) & (last < len(t_reference))
    gap_ends = np.concatenate([[0], np.cumsum(np.diff(t_reference) > MAX_GAP_S)])
    return inside & (gap_ends[np.maximum(first, 0)] == gap_ends[np.minimum(last, len(t_reference) - 1)])


def load(run_dir: Path, reference: Path) -> Attitudes:
    est = np.loadtxt(run_dir / "est.txt")
    t_reference, rotations = load_reference(reference)
    est = est[covered(est[:, 0], t_reference)]
    truth = Slerp(t_reference, rotations)
    return Attitudes(est[:, 0], Rotation.from_quat(est[:, 4:8]).inv().apply(UP), truth)


def rms_tilt_deg(attitudes: Attitudes, offsets: Offsets) -> float:
    modelled = offsets.body.apply(attitudes.truth(attitudes.t + offsets.shift_s).inv().apply(offsets.world_up))
    angle = np.arctan2(
        np.linalg.norm(np.cross(attitudes.up, modelled), axis=1), np.sum(attitudes.up * modelled, axis=1)
    )
    return float(np.degrees(np.sqrt(np.mean(angle**2))))


def jitter_deg(attitudes: Attitudes) -> float:
    """RMS change of the tilt error between images, over sqrt 2, in the reference's global frame."""
    error = np.cross(UP, attitudes.truth(attitudes.t).apply(attitudes.up))[:, :2]
    return float(np.degrees(np.sqrt(np.mean(np.sum(np.diff(error, axis=0) ** 2, axis=1)) / 2.0)))


def fit_shift(attitudes: Attitudes) -> float:
    def cost(shift: float) -> float:
        return rms_tilt_deg(attitudes, Offsets(shift, UP, Rotation.identity()))

    return float(minimize_scalar(cost, bounds=(-MAX_SHIFT_S, MAX_SHIFT_S), method="bounded").x)


def fit_world_up(attitudes: Attitudes, shift: float, body: Rotation) -> np.ndarray:
    mean = attitudes.truth(attitudes.t + shift).apply(body.inv().apply(attitudes.up)).mean(axis=0)
    return mean / np.linalg.norm(mean)


def fit_frames(attitudes: Attitudes, shift: float) -> Offsets:
    """The world vertical and the body rotation together, fitted in turns."""
    body = Rotation.identity()
    for _ in range(ITERATIONS):
        world_up = fit_world_up(attitudes, shift, body)
        body, _ = Rotation.align_vectors(attitudes.up, attitudes.truth(attitudes.t + shift).inv().apply(world_up))
    return Offsets(shift, world_up, body)


def describe(name: str, attitudes: Attitudes) -> str:
    identity = Rotation.identity()
    shift = fit_shift(attitudes)
    world_only = Offsets(shift, fit_world_up(attitudes, shift, identity), identity)
    steps = [Offsets(0.0, UP, identity), Offsets(shift, UP, identity), world_only, fit_frames(attitudes, shift)]
    raw, shifted, levelled, turned = (rms_tilt_deg(attitudes, o) for o in steps)
    world = np.degrees(steps[-1].world_up[:2])
    body = np.degrees(steps[-1].body.as_rotvec())
    return (
        f"{name:<32} tilt {raw:.2f} deg, + shift {shifted:.2f}, + world {levelled:.2f}, + body {turned:.2f}, "
        f"jitter {jitter_deg(attitudes):.3f} | "
        f"shift {1e3 * shift:+.1f} ms, world [{world[0]:+.2f} {world[1]:+.2f}] deg, "
        f"body [{body[0]:+.2f} {body[1]:+.2f} {body[2]:+.2f}] deg"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="RUN_DIR:GT_CSV_OR_EST_TXT")
    for item in ap.parse_args().runs:
        run_dir, reference = (Path(p) for p in item.split(":"))
        print(describe(run_dir.name, load(run_dir, reference)))


if __name__ == "__main__":
    main()
