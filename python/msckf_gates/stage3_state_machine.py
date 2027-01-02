"""Stage 3 gate: does the filter's motion state (still, straight, dynamic) follow the truth?

Simulated (msckf_gates.stage3_motion_states: figure-8, drone with take-off and landing, survey, cart, handheld, fast
rotation) and recorded: the default runs that msckf_gates.stage3_real left in the same output directory. Gated:

- Every known stay is followed. A known stay is 2 s or more in which the truth is clearly in one state; the filter must
  be in that state from 1.2 s after its start until 0.5 s before its end, but for dropouts of 0.2 s
  (msckf_gates.motion_states).
  Recorded stops are the exception: each must be entered, and how many are not held to the end is recorded. A real drone
  tilts by a few tenths of a degree while its motors run, and the filter leaves some stops for up to 1 s.
- UZH-FPV's hard landings are seen as a stop within 3 s, though the ground truth has ended by then. Recordings that end
  sooner cannot fail this: how many of them show no stop is recorded.
- No image is called still while the truth clearly moves, straight or not.
- Nothing is called straight where nothing ever travels straight, also where there is no truth. TUM-VI is not among
  them: its corridors and slides recordings walk straight for up to 11 s.

  python -m msckf_gates.stage3_state_machine [--datasets uzh ...] [--runs-from stage3_images_rest --run defaults_1]
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from msckf_gates.common import TRAVEL_CONE_DEG, GateReport, fnum, gate_out, read_csv
from msckf_gates.motion_states import (
    DYNAMIC,
    NO,
    STILL,
    STRAIGHT,
    YES,
    entry_delays,
    missed_stays,
    true_motion,
    true_still,
    with_truth,
)
from msckf_gates.sequences import Sequence, imu_csv
from msckf_gates.stage3_goal_check import DATASETS, counted_recordings
from msckf_gates.stage3_motion_states import SIMULATED, Rows, chosen_states, simulated_run, simulated_truth
from start_metrics import Poses, read_euroc_poses

STATES = (STILL, STRAIGHT, DYNAMIC)
NEVER_STRAIGHT = ("figure8", "handheld", "fast_rotation", "uzh")
# Known stays there must be at least, so that a check cannot pass for lack of any.
MIN_KNOWN = {"euroc": {STILL: 11, STRAIGHT: 4, DYNAMIC: 90}, "uzh": {DYNAMIC: 20}, "tumvi": {DYNAMIC: 60}}
HARD_HIT_MPS2 = 60.0  # as the filter's HardHitOptions
MIN_LANDINGS = 7  # UZH-FPV's hard ones with a recording that goes on for LANDED_WITHIN_S
LANDED_WITHIN_S = 3.0  # after the last hit
MAX_NAMED = 12  # missed stays spelled out in the report


@dataclass
class Verdict:
    """What the filter's states got wrong in some runs."""

    missed: dict[str, list[str]] = field(default_factory=lambda: {s: [] for s in STATES})  # by state: where
    known: dict[str, int] = field(default_factory=lambda: dict.fromkeys(STATES, 0))  # by state: true stays
    never_entered: int = 0  # true stops
    false_still: int = 0  # images
    straight: int = 0  # images, right or wrong


def judge_run(label: str, truth: Poses, frames: Rows) -> Verdict:
    t = np.array([fnum(f["t"]) for f in frames])
    keep = with_truth(truth, t)
    chosen = chosen_states(frames)
    true = true_motion(truth, t[keep])
    verdict = Verdict(straight=int(np.sum(chosen == STRAIGHT)))
    verdict.false_still = int(np.sum((chosen[keep] == STILL) & (true_still(truth, t[keep]) == NO)))
    delays = entry_delays(t[keep], np.where(true == STILL, YES, NO), chosen[keep] == STILL)
    verdict.never_entered = int(np.sum(~np.isfinite(delays)))
    for state in STATES:
        starts, verdict.known[state] = missed_stays(t[keep], true, chosen[keep], state)
        verdict.missed[state] = [f"{label} at {start - t[0]:.1f} s" for start in starts]
    return verdict


def last_hit(imu: np.ndarray) -> float | None:
    """Time of the last reading above HARD_HIT_MPS2, s. imu: rows of t (ns), gyro, acc."""
    hits = np.flatnonzero(np.linalg.norm(imu[:, 4:7], axis=1) > HARD_HIT_MPS2)
    return float(imu[hits[-1], 0]) * 1e-9 if hits.size else None


def landing_seen(hit: float, frames: Rows) -> bool:
    """Whether the filter stopped within LANDED_WITHIN_S of the hit."""
    t = np.array([fnum(f["t"]) for f in frames])
    return bool(np.any(chosen_states(frames)[(t >= hit) & (t <= hit + LANDED_WITHIN_S)] == STILL))


def goes_on(hit: float, frames: Rows) -> bool:
    """Whether the recording lasts long enough after the hit to judge the landing."""
    return fnum(frames[-1]["t"]) - hit >= LANDED_WITHIN_S


def check_landings(report: GateReport, flights: list[tuple[str, float, Rows]]) -> None:
    """flights: name, time of the last hit and images of each flight with one."""
    full = [f for f in flights if goes_on(*f[1:])]
    short = [f for f in flights if not goes_on(*f[1:])]
    missed, unseen = ([name for name, hit, frames in some if not landing_seen(hit, frames)] for some in (full, short))
    report.check("uzh: hard landings not seen as a stop", len(missed), "<=", 0)
    report.record("uzh: hard landings judged", len(full), None)
    report.record("uzh: recordings that end soon after the hit, without a stop", len(unseen), "lower")
    report.note(f"uzh, landings missed: {', '.join(missed) or 'none'}; without a stop, but short: {', '.join(unseen)}")


def total(runs: list[Verdict]) -> Verdict:
    return Verdict(
        missed={s: [m for r in runs for m in r.missed[s]] for s in STATES},
        known={s: sum(r.known[s] for r in runs) for s in STATES},
        never_entered=sum(r.never_entered for r in runs),
        false_still=sum(r.false_still for r in runs),
        straight=sum(r.straight for r in runs),
    )


def add_checks(report: GateReport, name: str, v: Verdict) -> None:
    for state in STATES:
        missed, known = v.missed[state], v.known[state]
        report.record(f"{name}: known {state} stays", known, None)
        metric = f"{name}: {state} stays not followed"
        if state == STILL and name in DATASETS:
            report.check(f"{name}: stops never entered", v.never_entered, "<=", 0)
            report.record(metric, len(missed), "lower")
        else:
            report.check(metric, len(missed), "<=", 0)
        named = ", ".join(missed[:MAX_NAMED]) + (" ..." if len(missed) > MAX_NAMED else "")
        report.note(
            f"{name}, {state}: {known - len(missed)} of {known} followed" + (f"; missed: {named}" * bool(missed))
        )
    report.check(f"{name}: images called still while moving", v.false_still, "<=", 0)
    if name in NEVER_STRAIGHT:
        report.check(f"{name}: images called straight, never true here", v.straight, "<=", 0)


def judge_simulated(scenario: str, number: int, out: Path) -> Verdict:
    simulated_run(scenario, number, TRAVEL_CONE_DEG, out)
    rows = read_csv(out / scenario / f"run_{number}" / "trajectory.csv")
    return judge_run(f"run_{number}", simulated_truth(rows), rows)


def check_simulated(report: GateReport, args: argparse.Namespace, out: Path) -> None:
    with ThreadPoolExecutor(args.workers) as executor:
        numbers = range(1, args.runs + 1)
        jobs = {s: [executor.submit(judge_simulated, s, n, out) for n in numbers] for s in args.sim}
        verdicts = {s: total([j.result() for j in runs]) for s, runs in jobs.items()}
    for scenario, verdict in verdicts.items():
        add_checks(report, scenario, verdict)
    if set(args.sim) == set(SIMULATED):
        known = total(list(verdicts.values())).known
        for state in STATES:
            report.check(f"simulated {state} stays to follow", known[state], ">=", 1)


def check_recorded(report: GateReport, args: argparse.Namespace) -> None:
    source = gate_out(args.runs_from)
    report.check(f"any {args.run} runs", len(list(source.glob(f"*_{args.run}/frames.csv"))), ">=", 1)

    def frames_csv(seq: Sequence) -> Path:
        return source / f"{seq.name}_{args.run}" / "frames.csv"

    for dataset, seqs in counted_recordings(args).items():
        there = [s for s in seqs if frames_csv(s).exists()]
        report.check(f"{dataset}: recordings without a run", len(seqs) - len(there), "<=", 0)
        runs = [judge_run(s.name, read_euroc_poses(s.gt), read_csv(frames_csv(s))) for s in there]
        verdict = total(runs)
        add_checks(report, dataset, verdict)
        for state, least in MIN_KNOWN.get(dataset, {}).items() if not args.only else ():
            report.check(f"{dataset}: enough known {state} stays", verdict.known[state], ">=", least)
        if dataset == "uzh":
            hits = [(s, last_hit(np.loadtxt(imu_csv(s), delimiter=","))) for s in there]
            flights = [(s.name, hit, read_csv(frames_csv(s))) for s, hit in hits if hit is not None]
            check_landings(report, flights)
            if not args.only:
                judged = sum(goes_on(hit, frames) for _, hit, frames in flights)
                report.check("uzh: enough hard landings", judged, ">=", MIN_LANDINGS)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim", nargs="*", choices=SIMULATED, default=list(SIMULATED))
    ap.add_argument("--runs", type=int, default=5, help="simulated, per scenario")
    ap.add_argument("--datasets", nargs="*", choices=DATASETS, default=list(DATASETS), help="none: simulation only")
    ap.add_argument("--runs-from", default="stage3_real", help="gate_out subdirectory of the recorded runs")
    ap.add_argument("--run", default="fej", help="which of a recording's runs: the end of its folder's name")
    ap.add_argument("--only", default="", help="recordings whose name contains this")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="stage3_state_machine", help="gate_out subdirectory")
    args = ap.parse_args()

    out = gate_out(args.out)
    report = GateReport("Stage 3: the motion state follows the truth")
    check_simulated(report, args, out)
    if args.datasets:
        check_recorded(report, args)
    return report.finish(out)


if __name__ == "__main__":
    raise SystemExit(main())
