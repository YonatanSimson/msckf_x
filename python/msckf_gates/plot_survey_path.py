"""Plots the simulated survey from above: the whole drive, and one turn enlarged.

The path is the IMU's. The dashed square is the 20 m x 20 m area.
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

from msckf_gates import stage3_motion_states, stage3_sim_landmarks
from msckf_gates.common import gate_out, read_csv, run, tool
from msckf_gates.plot_sim_motion import BLUE, INK, MUTED, style

AREA_M = 20.0
DURATION_S = stage3_motion_states.DURATION_S | stage3_sim_landmarks.DURATION_S


def drive(scenario: str, number: int, out: Path) -> np.ndarray:
    """t (s), x, y and z (m) of the true path, one column per image."""
    cmd = [tool("msckf_sim_eval"), "--scenario", scenario, "--static-start", "--landmark-density", 0.02]
    cmd += [
        "--runs",
        1,
        "--first-run",
        number,
        "--vary-path",
        "--duration",
        DURATION_S[scenario],
        "--trajectory",
        "--out",
        out,
    ]
    run(cmd, out / "run.log")
    rows = read_csv(out / "trajectory.csv")
    return np.array([[float(r[axis]) for r in rows] for axis in ("t", "x", "y", "z")])


def draw(ax, path: np.ndarray) -> None:
    ax.plot([0, AREA_M, AREA_M, 0, 0], [0, 0, AREA_M, AREA_M, 0], color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    ax.plot(path[0], path[1], color=BLUE, linewidth=2)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)", color=INK)
    ax.set_ylabel("y (m)", color=INK)
    style(ax)


def figure(path: np.ndarray):
    import matplotlib.pyplot as plt

    fig, (whole, turn) = plt.subplots(1, 2, figsize=(15, 7.5), layout="constrained")
    draw(whole, path)
    whole.set_title("Whole survey. Dashed: the 20 m x 20 m area", color=INK, loc="left")
    draw(turn, path)
    turn.set_xlim(13.0, 22.0)
    turn.set_ylim(-3.0, 4.5)
    turn.set_title("Turns at the right edge, enlarged", color=INK, loc="left")
    return fig


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=int, default=1, help="seed of the drive")
    parser.add_argument("--show", action="store_true", help="open a window (TkAgg) too")
    args = parser.parse_args()
    matplotlib.use("TkAgg" if args.show else "Agg")

    out = gate_out("plot_survey_path")
    fig = figure(drive("survey", args.run, out)[1:3])
    fig.savefig(out / "survey_path.png", dpi=100)
    print(out / "survey_path.png")
    if args.show:
        import matplotlib.pyplot as plt

        plt.show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
