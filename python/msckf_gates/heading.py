"""How far a filter's yaw is off and how far it says it may be, from the yaw error and yaw NEES of its images.

The yaw NEES alone cannot compare systems: the yaw is aligned at the first pose, but the covariance still holds the
uncertainty the filter started with. So the error, the claimed sigma and the starting sigma are given side by side.
"""

import math
from dataclasses import dataclass

import numpy as np

from msckf_gates.common import fnum


@dataclass(frozen=True)
class Heading:
    error_deg: float  # RMS over the run
    claimed_deg: float  # RMS of the filter's sigma
    start_deg: float  # its sigma at the first scored image


def heading_of(rows: list[dict[str, str]]) -> Heading | None:
    """None without a scored image. The sigma follows from NEES = (error / sigma)^2."""
    pairs = np.array([(fnum(r["yaw_err_deg"]), fnum(r["nees_yaw"])) for r in rows]).reshape(-1, 2)
    error, nees = pairs[np.isfinite(pairs).all(axis=1) & (pairs[:, 1] > 0)].T
    if not len(error):
        return None
    sigma = np.abs(error) / np.sqrt(nees)
    return Heading(rms(error), rms(sigma), float(sigma[0]))


def rms(values: np.ndarray) -> float:
    return math.sqrt(float(np.mean(values**2)))


def heading_table(systems: dict[str, list[Heading]]) -> str:
    """Medians over the sequences; systems without covariance have none and are left out."""
    lines = [
        "| System | Yaw error, deg | Claimed sigma, deg | Sigma at the first scored image, deg |",
        "| --- | ---: | ---: | ---: |",
    ]
    for label, headings in systems.items():
        if headings:
            columns = zip(*((h.error_deg, h.claimed_deg, h.start_deg) for h in headings))
            lines.append(f"| {label} | " + " | ".join(f"{np.median(c):.2f}" for c in columns) + " |")
    return "\n".join(lines) + "\n"
