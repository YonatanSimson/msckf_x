"""One OpenVIO run of the comparison (stage3_openvio): prepare the sequence,
run the unmodified binary, make sure the output is complete, score it.

Needs the OpenVIO clone in $MSCKF_OPENVIO (default ~/work/openvio), built:

    cmake -S . -B build -DTBB_FOUND=FALSE -DSUITESPARSE=OFF && cmake --build build -j8
"""

import fcntl
import hashlib
import os
import re
import shlex
import shutil
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from msckf_gates.common import run
from msckf_gates.comparison import Reference, Scores, clear_run, git_version, score, stamped_poses
from msckf_gates.openvio_data import lamaria_settings, link_dataset, options, prepared_dir, provenance, uzh_settings
from msckf_gates.sequences import Sequence

MIN_COVERAGE = 0.5  # share of the images with a pose; the paper counts less as a failed run
NOISE_KEYS = ("gyro_noise", "accel_noise")
MADE_FROM = "made_from.txt"


@dataclass(frozen=True)
class Run:
    seq: Sequence
    root: Path
    overrides: tuple[str, ...] = ()  # section.key=value

    @property
    def dir(self) -> Path:
        return self.root / self.seq.name


def openvio_dir() -> Path:
    return Path(os.environ.get("MSCKF_OPENVIO", Path.home() / "work" / "openvio"))


def openvio_tool() -> Path:
    return openvio_dir() / "build" / "bin" / "vio"


def require_build() -> None:
    if not openvio_tool().exists():
        raise SystemExit(f"{openvio_tool()} not found; build it first (see {Path(__file__).name})")


def config_of(seq: Sequence) -> tuple[Path, dict[str, object]]:
    """OpenVIO's config file for the sequence and our settings on top of it."""
    configs = openvio_dir() / "config"
    if seq.name.startswith("euroc_"):
        return configs / "euroc.yaml", {}
    if seq.name.startswith("tumvi_"):
        return configs / "tum_vi.yaml", {}
    if seq.name.startswith("uzh_"):
        return configs / "tum_vi.yaml", uzh_settings(seq)
    if seq.name.startswith("lamaria_") and not seq.name.startswith("lamaria_fisheye_"):
        return configs / "tum_vi.yaml", lamaria_settings(seq)
    raise ValueError(f"{seq.name}: no OpenVIO config")


def paper_variants(seq: Sequence) -> list[tuple[str, ...]]:
    """The overrides of the runs whose median the paper reports (Sec. IV-A), besides the unchanged one."""
    text = config_of(seq)[0].read_text()
    noise = {key: float(re.findall(rf"^\s*{key}: (\S+)", text, re.M)[0]) for key in NOISE_KEYS}
    variants = [tuple(f"imu.{key}={value * scale:.6g}" for key, value in noise.items()) for scale in (0.9, 1.1)]
    if seq.name.startswith(("euroc_", "tumvi_room")):
        variants += [("feature_tracker.epsilon=0.0099",), ("feature_tracker.epsilon=0.0098",)]
    return variants


def is_prepared(seq: Sequence) -> bool:
    """Whether the prepared folder is of this data; raises when the dataset itself is missing."""
    source = provenance(seq)
    marker = prepared_dir(seq).parent / "source.txt"
    return marker.exists() and marker.read_text() == source


def rebuild(seq: Sequence, log: Path) -> None:
    """Links the sequence and has OpenVIO's own script write its text files; the marker is written last."""
    marker, source = prepared_dir(seq).parent / "source.txt", provenance(seq)
    marker.unlink(missing_ok=True)
    if prepared_dir(seq).exists():
        shutil.rmtree(prepared_dir(seq))  # our links and text files; rmtree does not follow links
    script = openvio_dir() / "scripts" / "python" / "prepare_asl_dataset.py"
    printed = run([sys.executable, script, link_dataset(seq)], log=log)
    if "skipped" in printed:
        raise RuntimeError(printed.strip())
    marker.write_text(source)


@contextmanager
def prepared(seq: Sequence, log: Path) -> Iterator[None]:
    """Prepares the sequence if needed and keeps other runs and processes from rebuilding it meanwhile."""
    is_prepared(seq)  # raises before anything is created or removed
    prepared_dir(seq).parent.mkdir(parents=True, exist_ok=True)
    with (prepared_dir(seq).parent / "lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        while not is_prepared(seq):
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not is_prepared(seq):
                rebuild(seq, log)
            fcntl.flock(lock, fcntl.LOCK_SH)
        yield


def command(r: Run) -> list[str]:
    config, settings = config_of(r.seq)
    parts = [openvio_tool(), "odometry", "--dataset_path", prepared_dir(r.seq), "--config_path", config,
             "--output_path", r.dir / "est.txt", *options(settings), *(f"--{o}" for o in r.overrides)]  # fmt: skip
    return [str(p) for p in parts]


def made_from(r: Run) -> str:
    """Everything the run's trajectory depends on: options, data, OpenVIO's build and config."""
    config, build = config_of(r.seq)[0], openvio_tool().stat()
    lines = [shlex.join(command(r)), f"commit {git_version(openvio_dir())}",
             f"build {build.st_size} {build.st_mtime_ns}",
             f"config {hashlib.sha256(config.read_bytes()).hexdigest()}"]  # fmt: skip
    return "\n".join(lines) + "\n" + provenance(r.seq)


def require_same_origin(r: Run) -> None:
    """Raises unless the trajectory in the run's folder was made from the same options, data and OpenVIO."""
    record = r.dir / MADE_FROM
    if not record.exists() or record.read_text() != made_from(r):
        raise RuntimeError(f"{r.dir} was made with other options, data or OpenVIO; run without --reuse")


def require_complete(d: Path, images: int) -> None:
    """Raises unless the trajectory in d has every pose OpenVIO estimated, and covers enough of the images."""
    summary = re.search(r"images_with_state=(\d+)", (d / "run.log").read_text())
    if summary is None:
        raise RuntimeError(f"no run summary in {d / 'run.log'}: the run did not finish")
    poses = len(stamped_poses(d / "est.txt"))
    if poses != int(summary[1]) or poses < MIN_COVERAGE * images:
        raise RuntimeError(f"{poses} poses, {summary[1]} estimated, for {images} images in {d}")


def image_times(seq: Sequence) -> list[float]:
    return [float(t) for t in (prepared_dir(seq) / "cam_timestamps.txt").read_text().split()]


def run_openvio(r: Run) -> None:
    origin = made_from(r)
    run(command(r), log=r.dir / "run.log")
    (r.dir / MADE_FROM).write_text(origin)


def run_and_score(r: Run, reuse: bool) -> Scores | str:
    """The run's scores, or why it failed. With reuse a trajectory made the same way is only scored."""
    reused = reuse and (r.dir / MADE_FROM).exists()  # written last: a killed run is made again
    try:
        r.dir.mkdir(parents=True, exist_ok=True)
        if not reused:
            clear_run(r.dir, ["est.txt", "run.log", MADE_FROM])
        with prepared(r.seq, r.dir / "prepare.log"):
            if reused:
                require_same_origin(r)
            else:
                run_openvio(r)
            require_complete(r.dir, len(image_times(r.seq)))
        return score(r.dir / "est.txt", Reference(r.seq.gt, "euroc", "se3"), r.seq.gt)
    except (RuntimeError, OSError, ValueError) as e:
        return f"{type(e).__name__}: {e}"
