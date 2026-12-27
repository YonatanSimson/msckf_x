"""Stage 3 study: how many clones the filter's window should hold.

A longer window gives each track more baseline and more images, at a cost that
grows about quadratically. Compares window sizes with the present one (11) on
the ATE, the consistency and the rejected tracks of every sequence.

  python -m msckf_gates.stage3_window_study [--datasets euroc uzh ...] [--clones 15 20 30] [--fej]
"""

from msckf_gates.stage3_noise_study import Setting, run_study, study_parser


def window_settings(sizes: list[int]) -> list[Setting]:
    return [Setting(f"clones_{size}", ("--clones", str(size))) for size in sizes]


def main() -> int:
    ap = study_parser(__doc__)
    ap.set_defaults(datasets=["euroc", "tumvi", "uzh", "lamaria"])
    ap.add_argument("--clones", type=int, nargs="+", default=[15, 20, 30], help="window sizes, besides the present 11")
    ap.add_argument("--out", default="stage3_window_study", help="gate_out subdirectory")
    args = ap.parse_args()
    return run_study("Stage 3 study: window size", window_settings(args.clones), args)


if __name__ == "__main__":
    raise SystemExit(main())
