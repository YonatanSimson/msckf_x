"""The rule that ends stage 3: msckf_x is equal to or better than OpenVINS. Fixed before the runs were made.

Every system runs each recording several times. A run is lost when

- it failed or diverged,
- its position error is over a tenth of the path,
- it has poses for less than half of the recording's time, or
- its last pose is more than 5 % of that time before the end. With ground truth only at the start, stopping early would
  look accurate.

A lost run counts as an infinite error, so a recording is lost when most of its runs are.

msckf_x passes on a dataset when

- it loses no recording, and
- the geometric mean, over the recordings that both finished, of its median ATE over OpenVINS's is at most 1.

The goal is reached when it passes on all datasets. The interval (90 %, bootstrap over recordings) tells how far another
choice of recordings could move the ratio. It is reported and not part of the rule.
"""

import math
from dataclasses import dataclass

import numpy as np

MAX_RATIO = 1.0
MIN_COVERAGE = 0.5  # share of the recording's time between the first and the last pose
MAX_MISSING_END = 0.05  # share of the recording's time after the last pose
RESAMPLES = 10000
INTERVAL_PCT = (5.0, 95.0)

# Which recordings count is known before any run: of these many, those with ground truth dense enough to score, at 100
# images or more. That leaves out LaMAria R_11 to R_13, whose ground truth comes every 0.2 s.
RECORDINGS = {"euroc": 11, "tumvi": 14, "uzh": 16, "lamaria_rectified": 13}
MIN_TRUE_IMAGES = 100
MAX_TRUTH_SPACING_S = 0.1  # median

Ates = dict[str, list[float]]  # by recording, one per run; infinite when lost


@dataclass(frozen=True)
class Verdict:
    ratio: float  # NaN when there is no recording both finished
    interval: tuple[float, float]
    compared: int  # recordings
    ours_better: int
    ours_lost: list[str]
    openvins_lost: list[str]

    @property
    def passed(self) -> bool:
        return not self.ours_lost and self.ratio <= MAX_RATIO


def median(ates: list[float]) -> float:
    """Of an odd number of runs, so that one lost run gives no infinite mean of two."""
    if len(ates) % 2 == 0:
        raise ValueError(f"an even number of runs: {len(ates)}")
    return float(np.median(ates))


def interval(logs: np.ndarray) -> tuple[float, float]:
    rng = np.random.default_rng(0)
    means = rng.choice(logs, size=(RESAMPLES, len(logs))).mean(axis=1)
    low, high = np.exp(np.percentile(means, INTERVAL_PCT))
    return float(low), float(high)


def verdict(ours: Ates, openvins: Ates) -> Verdict:
    if ours.keys() != openvins.keys() or not ours:
        raise ValueError("the systems must have the same recordings, at least one")
    a, b = ({name: median(runs) for name, runs in system.items()} for system in (ours, openvins))
    both = [n for n in a if math.isfinite(a[n]) and math.isfinite(b[n])]
    logs = np.log([a[n] / b[n] for n in both])
    return Verdict(
        ratio=float(np.exp(logs.mean())) if both else math.nan,
        interval=interval(logs) if both else (math.nan, math.nan),
        compared=len(both),
        ours_better=int(np.sum(logs < 0)),
        ours_lost=[n for n in a if math.isinf(a[n])],
        openvins_lost=[n for n in b if math.isinf(b[n])],
    )
