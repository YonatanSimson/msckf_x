"""Plots the simulated drone's flight: from above, and its height and speed over time."""

import argparse

import matplotlib
import numpy as np

from msckf_gates.common import gate_out
from msckf_gates.plot_sim_motion import BLUE, INK, style
from msckf_gates.plot_survey_path import drive


def figure(flight: np.ndarray):
    import matplotlib.pyplot as plt

    t, x, y, z = flight
    speed = np.linalg.norm(np.gradient(flight[1:], t, axis=1), axis=0)
    fig, axes = plt.subplot_mosaic([["above", "height"], ["above", "speed"]], figsize=(15, 7), layout="constrained")
    axes["above"].plot(x, y, color=BLUE, linewidth=1)
    axes["above"].plot(x[[0, -1]], y[[0, -1]], "o", color=INK, markersize=8, linestyle="none")
    axes["above"].set_aspect("equal")
    axes["height"].plot(t, z, color=BLUE, linewidth=2)
    axes["speed"].plot(t, speed, color=BLUE, linewidth=2)
    labels = {"above": ("x (m)", "y (m)"), "height": ("time (s)", "height (m)"), "speed": ("time (s)", "speed (m/s)")}
    titles = {"above": "From above. Dots: take-off and landing", "height": "Height", "speed": "Speed"}
    for name, ax in axes.items():
        ax.set_title(titles[name], color=INK, loc="left")
        ax.set_xlabel(labels[name][0], color=INK)
        ax.set_ylabel(labels[name][1], color=INK)
        style(ax)
    return fig


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=int, default=1, help="seed of the flight")
    parser.add_argument("--show", action="store_true", help="open a window (TkAgg) too")
    args = parser.parse_args()
    matplotlib.use("TkAgg" if args.show else "Agg")

    out = gate_out("plot_drone_path")
    fig = figure(drive("drone", args.run, out))
    fig.savefig(out / "drone_path.png", dpi=100)
    print(out / "drone_path.png")
    if args.show:
        import matplotlib.pyplot as plt

        plt.show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
