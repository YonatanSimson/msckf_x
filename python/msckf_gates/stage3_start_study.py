"""Stage 3 study: guards against a bad first update after a start from rest.

A drone idling on a table sees the wood 0.4 m away move with its shake. Where
the zero-velocity update takes that for motion, the state drifts on the IMU
alone, a few millimetres of motion then pass the parallax test, and many good
features correct a wrong state in one step (EuRoC MH_03). Compares on every
dataset, with the present settings: the new stop test with its shake limit down to 1 px
(close to the test it replaced, not the same), and a least baseline between a feature's camera positions. Images held
while the ground truth moves count the price of the stop test.

  python -m msckf_gates.stage3_start_study [--datasets euroc uzh ...] [--fej]
"""

from msckf_gates.stage3_noise_study import Setting, run_study, study_parser


def guard_settings(baseline_m: float, shake_px: float) -> list[Setting]:
    baseline = ("--min-baseline", f"{baseline_m:g}")
    shake = ("--zupt-shake", f"{shake_px:g}")
    return [Setting(f"shake_{shake_px:g}px", shake), Setting(f"baseline_{100 * baseline_m:g}cm", baseline)]


def main() -> int:
    ap = study_parser(__doc__)
    ap.set_defaults(datasets=["euroc", "tumvi", "uzh", "lamaria", "lamaria_fisheye"])
    ap.add_argument("--baseline", type=float, default=0.05, help="m")
    ap.add_argument("--shake", type=float, default=1.0, help="px")
    ap.add_argument("--out", default="stage3_start_study", help="gate_out subdirectory")
    args = ap.parse_args()
    return run_study("Stage 3 study: guards at the start", guard_settings(args.baseline, args.shake), args)


if __name__ == "__main__":
    raise SystemExit(main())
