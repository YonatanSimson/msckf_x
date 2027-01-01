"""The filter's motion states against the ground truth: still, straight travel, other motion.

The true motion of an image is judged over the time before it, as the filter does. It is clearly in a state, clearly
not, or in between; in between, either answer of the filter is right. For straight travel the clear cases are the
filter's own limits to enter and to leave (include/msckf/filter/straight_travel.h).
"""

from dataclasses import dataclass

import numpy as np

from start_metrics import Poses, covered

STEP_S = 0.2  # velocities are differences of ground-truth positions this far apart
STILL_WINDOW_S, STRAIGHT_WINDOW_S = 0.5, 1.0
STILL_MPS, MOVING_MPS = 0.03, 0.10
STILL_RPS = 0.005  # 0.3 deg in 1 s moves a point by 2 px: a drone that tilts as its motors spin up is no longer still
STRAIGHT_RPS, STRAIGHT_MPS2, STRAIGHT_MPS = 0.05, 0.35, 0.4  # to enter
BENT_RPS, BENT_MPS2, SLOW_MPS = 0.10, 0.70, 0.2  # to leave
MIN_STAY_S = 1.5  # a true stay in a state must last this long to count as an event

SWITCH_S = 1.2  # by then the filter must have followed: it judges a window of 1 s
EARLY_EXIT_S = 0.5  # the filter may leave this early: the truth averages over the time before an image
MAX_DROPOUT_S = 0.2  # out of the state in one piece
TURNING_RPS = 0.10  # surely not still
MAX_GAP_S = 0.5  # between images with ground truth; a stay does not go on across a longer one
HALF_IMAGE_S = 0.025  # at 20 Hz: dropouts are whole images, so their limit needs this tolerance
KNOWN_STAY_S = 2.0  # the true stays that it must follow

YES, NO, BETWEEN = 1, 0, -1
STILL, STRAIGHT, DYNAMIC, UNCLEAR = "still", "straight", "dynamic", ""


@dataclass(frozen=True)
class StateScore:
    """How the filter's answer for one state fits the truth. Times in s, counts of images or of events."""

    images: int  # with ground truth
    true_images: int  # clearly in the state
    found: int  # of these, the filter says so too
    not_true: int  # clearly not in the state
    wrong: int  # of these, the filter says it is
    claimed: int  # the filter says it is
    delays: list[float]  # from the start of every true stay to the filter's switch; inf when it never switches
    late_exits: list[float]  # how long the filter keeps the state while the motion clearly is another
    switches: int  # of the filter, into the state


def rates(truth: Poses, t: np.ndarray, window: float) -> tuple[np.ndarray, np.ndarray]:
    """Net rotation (rad/s) and distance (m/s) over the window before t."""
    now, before = truth.at(t), truth.at(t - window)
    turn = (before.R.inv() * now.R).magnitude() / window
    return turn, np.linalg.norm(now.p - before.p, axis=1) / window


def velocities(truth: Poses, t: np.ndarray) -> np.ndarray:
    return (truth.at(t).p - truth.at(t - STEP_S).p) / STEP_S


def judged(yes: np.ndarray, no: np.ndarray) -> np.ndarray:
    return np.where(yes, YES, np.where(no, NO, BETWEEN))


def true_still(truth: Poses, t: np.ndarray) -> np.ndarray:
    turn, speed = rates(truth, t, STILL_WINDOW_S)
    return judged((speed < STILL_MPS) & (turn < STILL_RPS), (speed > MOVING_MPS) | (turn > TURNING_RPS))


def true_straight(truth: Poses, t: np.ndarray) -> np.ndarray:
    turn, _ = rates(truth, t, STRAIGHT_WINDOW_S)
    now, before = velocities(truth, t), velocities(truth, t - STRAIGHT_WINDOW_S)
    speed, change = np.linalg.norm(now, axis=1), np.linalg.norm(now - before, axis=1) / STRAIGHT_WINDOW_S
    straight = (turn < STRAIGHT_RPS) & (change < STRAIGHT_MPS2) & (speed > STRAIGHT_MPS)
    return judged(straight, (turn > BENT_RPS) | (change > BENT_MPS2) | (speed < SLOW_MPS))


def true_motion(truth: Poses, t: np.ndarray) -> np.ndarray:
    """The state of every image by name; UNCLEAR where one of the two special states is in between."""
    still, straight = true_still(truth, t), true_straight(truth, t)
    names = np.full(len(t), UNCLEAR, dtype=object)
    names[(still == NO) & (straight == NO)] = DYNAMIC
    names[straight == YES] = STRAIGHT
    names[still == YES] = STILL
    return names


def missed_stays(t: np.ndarray, true: np.ndarray, chosen: np.ndarray, state: str) -> tuple[list[float], int]:
    """The starts of the long true stays in the state that the filter did not follow, and how many there were.

    To follow is to be in the state from SWITCH_S after the start to EARLY_EXIT_S before the end, but for dropouts of
    at most MAX_DROPOUT_S.
    """
    known = [(a, b) for a, b in unbroken_stays(t, true == state) if t[b - 1] - t[a] >= KNOWN_STAY_S]
    missed = [
        float(t[a]) for a, b in known if longest_dropout(t[a:b], chosen[a:b] != state) > MAX_DROPOUT_S + HALF_IMAGE_S
    ]
    return missed, len(known)


def longest_dropout(t: np.ndarray, out: np.ndarray) -> float:
    """The longest time in one piece that `out` holds, within the part of the stay the filter must follow."""
    judged_part = (t >= t[0] + SWITCH_S) & (t <= t[-1] - EARLY_EXIT_S)
    t, out = t[judged_part], out[judged_part]
    return max((float(t[min(b, len(t) - 1)] - t[a]) for a, b in stays(out)), default=0.0)


def with_truth(truth: Poses, t: np.ndarray) -> np.ndarray:
    """The images whose whole past window has ground truth."""
    first = t - STRAIGHT_WINDOW_S - STEP_S
    return covered(truth, t) & covered(truth, first) & covered(truth, t - STRAIGHT_WINDOW_S)


def stays(mask: np.ndarray) -> list[tuple[int, int]]:
    """First and one past the last index of every run of True."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(int), [0]])))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def unbroken_stays(t: np.ndarray, mask: np.ndarray) -> list[tuple[int, int]]:
    """The stays, split where the images with ground truth pause."""
    cuts = np.flatnonzero(np.diff(t) > MAX_GAP_S) + 1
    parts = zip([0, *cuts.tolist()], [*cuts.tolist(), len(t)])
    return [(first + a, first + b) for first, last in parts for a, b in stays(mask[first:last])]


def entry_delays(t: np.ndarray, true: np.ndarray, claimed: np.ndarray) -> list[float]:
    delays = []
    for start, end in unbroken_stays(t, true == YES):
        if t[end - 1] - t[start] < MIN_STAY_S:
            continue
        hits = np.flatnonzero(claimed[start:end])
        delays.append(float(t[start + hits[0]] - t[start]) if hits.size else float("inf"))
    return delays


def exit_delays(t: np.ndarray, true: np.ndarray, claimed: np.ndarray) -> list[float]:
    """For every stay of the filter in the state: the longest time in one piece that the motion clearly was not."""
    delays = []
    for start, end in stays(claimed):
        wrong = [t[min(start + b, len(t) - 1)] - t[start + a] for a, b in stays(true[start:end] == NO)]
        delays.append(float(max(wrong, default=0.0)))
    return delays


def score(t: np.ndarray, true: np.ndarray, claimed: np.ndarray) -> StateScore:
    """t, true (YES, NO, BETWEEN) and claimed (bool) of the images with ground truth."""
    return StateScore(
        images=len(t),
        true_images=int(np.sum(true == YES)),
        found=int(np.sum((true == YES) & claimed)),
        not_true=int(np.sum(true == NO)),
        wrong=int(np.sum((true == NO) & claimed)),
        claimed=int(np.sum(claimed)),
        delays=entry_delays(t, true, claimed),
        late_exits=exit_delays(t, true, claimed),
        switches=len(stays(claimed)),
    )


def switch_images(states: np.ndarray, into: str, out_of: str | None = None) -> np.ndarray:
    """The first images of a state (by name, one per image), optionally only right after another state."""
    entered = np.flatnonzero((states[1:] == into) & (states[:-1] != into)) + 1
    return entered if out_of is None else entered[states[entered - 1] == out_of]


def pooled(scores: list[StateScore]) -> StateScore:
    counts = ("images", "true_images", "found", "not_true", "wrong", "claimed", "switches")
    return StateScore(
        **{name: sum(getattr(s, name) for s in scores) for name in counts},
        delays=[d for s in scores for d in s.delays],
        late_exits=[d for s in scores for d in s.late_exits],
    )
