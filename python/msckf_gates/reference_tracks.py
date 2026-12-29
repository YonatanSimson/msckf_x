"""Tracks of other systems' front ends on EuRoC cam0, in tracker_eval's tracks.csv format.

basalt   Basalt's own optical flow with its EuRoC settings (its Python module, see tracker_compare)
visloc   visloc-rs, mono, with the recipe of msckf_gates.stage3_visloc
okvis2   OKVIS2 with its EuRoC settings, but one camera and no loop closures. Needs tools/okvis2_tracks
         (see its CMakeLists.txt), built in the build folder.
"""

import csv
import os
import re
from collections.abc import Callable
from pathlib import Path

from msckf_gates.common import euroc_images, run, tool
from msckf_gates.sequences import Sequence
from msckf_gates.stage3_visloc import recipe_of, visloc_demo, write_config

EUROC_SIZE = (752, 480)


def okvis2_dir() -> Path:
    return Path(os.environ.get("MSCKF_OKVIS2", Path.home() / "work" / "okvis2"))


def write_basalt(seq: Sequence, d: Path) -> Path:
    import tracker_compare as compare  # loads Basalt's module, which only this needs

    euroc = Path(seq.cam[1])
    images = compare.Sequence(seq.name, "euroc", euroc_images(euroc / "mav0" / "cam0"), [],
                              compare.BASALT_REPO / "data" / "euroc_config.json",
                              width=EUROC_SIZE[0], height=EUROC_SIZE[1])  # fmt: skip
    compare.run_basalt(images, compare.Variant("basalt", "basalt"), d)
    return d / "tracks.csv"


def convert_visloc_dump(dump: Path, tracks: Path) -> None:
    """visloc's --dump-tracks file, of one camera, in tracker_eval's format."""
    with open(dump, newline="") as source, open(tracks, "w") as target:
        target.write("frame,t_ns,track,u,v\n")
        for row in csv.DictReader(source):
            target.write(f"{row['frame_id']},{row['timestamp_ns']},{row['track_id']},{row['x']},{row['y']}\n")


def write_visloc(seq: Sequence, d: Path) -> Path:
    recipe = recipe_of(seq)
    write_config(recipe, d / "config.json")
    run([visloc_demo(), "--euroc-dir", recipe.dataset, "--calibration", recipe.calibration, "--config",
         d / "config.json", "--mono", *recipe.flags, "--threads", 2, "--no-trace", "--no-marg-data",
         "--out-dir", d, "--dump-tracks", d / "dump.csv"], log=d / "run.log")  # fmt: skip
    convert_visloc_dump(d / "dump.csv", d / "tracks.csv")
    return d / "tracks.csv"


def mono_config(shipped: str) -> str:
    """OKVIS2's stereo settings with the first camera only, as odometry."""
    cameras = [m.start() for m in re.finditer(r"^ +- \{T_SC:", shipped, flags=re.M)]
    end = shipped.index("# additional camera parameters")
    mono = shipped[: cameras[1]] + shipped[end:]
    mono = mono.replace("sync_cameras: [0, 1]", "sync_cameras: [0]")
    return mono.replace("do_loop_closures: true", "do_loop_closures: false")


def write_okvis2(seq: Sequence, d: Path) -> Path:
    (d / "config.yaml").write_text(mono_config((okvis2_dir() / "config" / "euroc.yaml").read_text()))
    run([tool("okvis2_tracks/okvis2_tracks"), d / "config.yaml", Path(seq.cam[1]) / "mav0", okvis2_dir() / "resources",
         d / "tracks.csv"], log=d / "run.log")  # fmt: skip
    return d / "tracks.csv"


WRITERS: dict[str, Callable[[Sequence, Path], Path]] = {
    "basalt": write_basalt,
    "visloc": write_visloc,
    "okvis2": write_okvis2,
}


def make_reference_tracks(seq: Sequence, system: str, tracks: Path) -> None:
    """Writes the tracks unless they exist; an interrupted run leaves none."""
    if tracks.exists():
        return
    partial = tracks.parent / "partial"
    partial.mkdir(parents=True, exist_ok=True)
    WRITERS[system](seq, partial).rename(tracks)
