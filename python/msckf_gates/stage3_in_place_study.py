"""Stage 3 study: should a device held in place, but turning, be a start?

The in-place start claims zero velocity from a hand-held device that only
wobbles. The hand-off is good, but without parallax no feature then corrects
the filter, and it drifts on the IMU alone. Compares it with the
present wait until the device stands still or moves. Whole runs: each start is part of its system.

  python -m msckf_gates.stage3_in_place_study [--datasets euroc uzh ...] [--fej]
"""

from msckf_gates.stage3_noise_study import Setting, run_study, study_parser

IN_PLACE = Setting("in_place", ("--in-place",))


def main() -> int:
    ap = study_parser(__doc__)
    ap.set_defaults(datasets=["euroc", "tumvi", "uzh", "lamaria"])
    ap.add_argument("--out", default="stage3_in_place_study", help="gate_out subdirectory")
    return run_study("Stage 3 study: in-place starts", [IN_PLACE], ap.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
