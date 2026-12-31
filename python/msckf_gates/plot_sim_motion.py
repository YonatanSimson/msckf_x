"""Plots the simulated cart's x, y and z over time, and how far the filter is off on each axis.

Left: the true motion and the estimate. Right: estimate minus truth for the
defaults and without landmarks near the line of travel, with the band the
filter claims (2 sigma, right 95 % of the time). One run; the default is the
run whose final error with the defaults is the median of stage3_sim_landmarks
with the same lens.
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

from msckf_gates.common import DEFAULT_FILTER, gate_out, read_csv, run, tool
from msckf_gates.stage3_sim import DEFAULTS, START
from msckf_gates.stage3_sim_landmarks import LENSES, SETTINGS

SHOWN = {DEFAULTS: "Error, defaults", "beyond 30 deg": "Error, no landmarks within 30° of travel"}
AXES = ("x", "y", "z")
INK, MUTED, GRID, STOP, BLUE = "#191919", "#666666", "#e6e6e6", "#f0f0f0", "#257de0"
LENS = "fisheye150"
STANDING_STILL = 0.01  # m/s


def median_run(folder: Path) -> int:
    """The run whose final position error is the (lower) median."""
    final: dict[int, float] = {}
    for path in sorted(folder.glob("from_*/epochs.csv")):
        final.update({int(r["run"]): float(r["pos_err_m"]) for r in read_csv(path)})
    if not final:
        raise FileNotFoundError(f"no runs in {folder}: run stage3_sim_landmarks first, or pass --run")
    return sorted(final, key=lambda k: final[k])[(len(final) - 1) // 2]


def simulate(setting: str, number: int, out: Path) -> dict[str, np.ndarray]:
    folder = out / setting.replace(" ", "_")
    folder.mkdir(parents=True, exist_ok=True)
    cmd = [
        tool("msckf_sim_eval"),
        "--scenario",
        "cart",
        *START["cart"],
        *DEFAULT_FILTER,
        *SETTINGS[setting],
        *LENSES[LENS],
    ]
    run([*cmd, "--runs", 1, "--first-run", number, "--trajectory", "--out", folder], folder / "run.log")
    rows = read_csv(folder / "trajectory.csv")
    table = {name: np.array([float(r[name]) for r in rows]) for name in rows[0]}
    table["t"] = table["t"] - table["t"][0]
    return table


def stops(motion: dict[str, np.ndarray]) -> list[tuple[float, float]]:
    """Intervals (s) in which the cart stands still."""
    t = motion["t"]
    speed = np.linalg.norm([np.gradient(motion[a], t) for a in AXES], axis=0)
    still = np.concatenate([[False], speed < STANDING_STILL, [False]])
    edges = np.flatnonzero(np.diff(still.astype(int)))
    return [(float(t[a]), float(t[b - 1])) for a, b in edges.reshape(-1, 2) if t[b - 1] - t[a] > 0.5]


def style(ax) -> None:
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)


def draw_motion(ax, axis: str, motion: dict[str, np.ndarray]) -> None:
    ax.plot(motion["t"], motion[axis], color=INK, linewidth=2, label="Truth")
    ax.plot(motion["t"], motion[f"{axis}_est"], color=BLUE, linewidth=2, linestyle=(0, (4, 2)), label="Estimate")
    ax.set_ylabel(f"{axis} (m)", color=INK)


def draw_error(ax, axis: str, motion: dict[str, np.ndarray]) -> None:
    claimed = 2.0 * motion[f"{axis}_sigma"]
    error = motion[f"{axis}_est"] - motion[axis]
    ax.fill_between(motion["t"], -claimed, claimed, color=BLUE, alpha=0.2, linewidth=0, label="Claimed (2 sigma)")
    ax.plot(motion["t"], error, color=BLUE, linewidth=2, label="Estimate - truth")


def figure(motions: dict[str, dict[str, np.ndarray]], number: int):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1 + len(motions), figsize=(15, 9), sharex=True, layout="constrained")
    for row, axis in zip(axes, AXES):
        draw_motion(row[0], axis, motions[DEFAULTS])
        for ax, motion in zip(row[1:], motions.values()):
            draw_error(ax, axis, motion)
            ax.sharey(row[1])
        row[1].set_ylabel(f"{axis} error (m)", color=INK)
        for ax in row:
            style(ax)
            for start, end in stops(motions[DEFAULTS]):
                ax.axvspan(start, end, color=STOP, zorder=0)
    for ax, title in zip(axes[0], ["Motion", *(SHOWN[name] for name in motions)]):
        ax.set_title(title, color=INK, loc="left")
    axes[0, 0].legend(frameon=False, labelcolor=INK)
    axes[0, 1].legend(frameon=False, labelcolor=INK)
    for ax in axes[-1]:
        ax.set_xlabel("Time after the start (s)", color=INK)
    fig.suptitle(f"Simulated cart, run {number}. Gray: standing still", color=INK, ha="left", x=0.01)
    return fig


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=int, help="noise seed; default: the median run")
    parser.add_argument("--show", action="store_true", help="open a window (TkAgg) too")
    args = parser.parse_args()
    matplotlib.use("TkAgg" if args.show else "Agg")

    number = args.run or median_run(gate_out(f"stage3_sim_landmarks_{LENS}") / DEFAULTS)
    out = gate_out("plot_sim_motion")
    fig = figure({name: simulate(name, number, out) for name in SHOWN}, number)
    fig.savefig(out / "cart_xyz.png", dpi=110)
    print(out / "cart_xyz.png")
    if args.show:
        import matplotlib.pyplot as plt

        plt.show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
