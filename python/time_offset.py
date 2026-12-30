"""Clock offset between trajectories and their ground truth, from how much they turn between images.

Relative rotations do not depend on either global frame, nor on a constant attitude error. A shift that all systems
share on a sequence is the ground truth's; one that only a system has is its own. Positive: the ground truth matches
later than its time stamps say.

  python python/time_offset.py --gt GT_CSV EST_TXT...
"""

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.spatial.transform import Rotation, Slerp

from attitude_offset import MAX_SHIFT_S, covered, load_reference

STEP = 4  # images between the poses compared
GRID_S = 0.003


def turns(attitudes: Rotation) -> Rotation:
    return attitudes[:-STEP].inv() * attitudes[STEP:]


def time_offset(est: Path, gt: Path) -> float:
    """Seconds to add to the estimate's times to find its ground truth."""
    t_gt, R_gt = load_reference(gt)
    t_est, R_est = load_reference(est)
    keep = covered(t_est, t_gt)
    if np.sum(keep) <= STEP:
        raise ValueError(f"{gt} does not cover {est}")
    truth, turned = Slerp(t_gt, R_gt), turns(R_est[keep]).inv()

    def cost(shift: float) -> float:
        return float(np.median((turned * turns(truth(t_est[keep] + shift))).magnitude()))

    grid = np.arange(-MAX_SHIFT_S + GRID_S, MAX_SHIFT_S - GRID_S / 2, GRID_S)
    best = float(grid[np.argmin([cost(s) for s in grid])])
    return float(minimize_scalar(cost, bounds=(best - GRID_S, best + GRID_S), method="bounded").x)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", type=Path, required=True)
    ap.add_argument("est", type=Path, nargs="+")
    args = ap.parse_args()
    for est in args.est:
        print(f"{1e3 * time_offset(est, args.gt):+6.1f} ms  {est}")


if __name__ == "__main__":
    main()
