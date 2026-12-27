"""Short clips of a recording, chosen at random where the device rests or moves,
for starting different systems at the same moments."""

import random
from pathlib import Path

import numpy as np

from euroc_layout import link
from start_metrics import Poses, covered

STILL_M = 0.05  # moved at most this far in the first PROBE_S
MOVING_M = 0.5  # at least this far
PROBE_S = 1.0
STEP_S = 0.5  # between the moments considered
SPACING_S = 5.0  # between chosen moments
IMU_MARGIN_NS = 100_000_000


def moments(truth: Poses, begin: float, end: float) -> dict[str, list[float]]:
    """Times in [begin, end] with ground truth, by whether the device rests or moves just after them."""
    t = np.arange(begin, end, STEP_S)
    probes = np.linspace(0.0, PROBE_S, 11)
    t = t[np.all([covered(truth, t + p) for p in probes], axis=0)] if len(t) else t
    if not len(t):
        return {"still": [], "moving": []}
    path = np.array([truth.at(t + p).p for p in probes])
    furthest = np.max(np.linalg.norm(path - path[0], axis=2), axis=0)
    return {"still": t[furthest <= STILL_M].tolist(), "moving": t[furthest >= MOVING_M].tolist()}


def choose(candidates: list[tuple[str, float]], count: int, seed: int) -> list[tuple[str, float]]:
    """At most count random (recording, time), those of one recording at least SPACING_S apart."""
    order, chosen = list(candidates), list[tuple[str, float]]()
    random.Random(seed).shuffle(order)
    for name, t in order:
        if len(chosen) < count and all(name != n or abs(t - u) >= SPACING_S for n, u in chosen):
            chosen.append((name, t))
    return sorted(chosen)


def within(csv: Path, begin_ns: int, end_ns: int) -> list[str]:
    """The header and the rows stamped in [begin_ns, end_ns]."""
    header, *rows = csv.read_text().splitlines()
    return [header, *(r for r in rows if r.strip() and begin_ns <= int(r.split(",", 1)[0]) <= end_ns)]


def cut_clip(source: Path, clip: Path, span_ns: tuple[int, int]) -> None:
    """The EuRoC-layout folder clip with source's cam0 (linked) and IMU over span_ns."""
    begin, end = span_ns
    cam, imu = clip / "mav0" / "cam0", clip / "mav0" / "imu0"
    (cam / "data").mkdir(parents=True, exist_ok=True)
    imu.mkdir(parents=True, exist_ok=True)
    images = within(source / "mav0" / "cam0" / "data.csv", begin, end)
    for row in images[1:]:
        name = row.split(",")[1].strip()
        link(source / "mav0" / "cam0" / "data" / name, cam / "data" / name)
    (cam / "data.csv").write_text("\n".join(images) + "\n")
    samples = within(source / "mav0" / "imu0" / "data.csv", begin - IMU_MARGIN_NS, end + IMU_MARGIN_NS)
    (imu / "data.csv").write_text("\n".join(samples) + "\n")
    for sensor in ("cam0", "imu0"):
        if (source / "mav0" / sensor / "sensor.yaml").exists():
            link(source / "mav0" / sensor / "sensor.yaml", clip / "mav0" / sensor / "sensor.yaml")
