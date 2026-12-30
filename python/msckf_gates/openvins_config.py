"""Changes to a copy of an OpenVINS config folder."""

import re
from pathlib import Path


def set_options(folder: Path, options: dict[str, str]) -> None:
    """Of the estimator; raises when one is not there exactly once."""
    path = folder / "estimator_config.yaml"
    text = path.read_text()
    for key, value in options.items():
        text, found = re.subn(rf"^{key}: \S+", f"{key}: {value}", text, flags=re.M)
        if found != 1:
            raise RuntimeError(f"{key} is in {path} {found} times")
    path.write_text(text)


def option(folder: Path, key: str) -> str:
    found = re.findall(rf"^{key}: (\S+)", (folder / "estimator_config.yaml").read_text(), flags=re.M)
    if len(found) != 1:
        raise RuntimeError(f"{key} is in the config of {folder} {len(found)} times")
    return found[0]


def scale_imu_noise(folder: Path, factor: float) -> None:
    """White noise and random walks of both sensors."""
    path = folder / "kalibr_imu_chain.yaml"
    text, found = re.subn(
        r"^(\s*\w+_(?:noise_density|random_walk): )(\S+)",
        lambda m: f"{m[1]}{float(m[2]) * factor}",
        path.read_text(),
        flags=re.M,
    )
    if found != 4:
        raise RuntimeError(f"{path} has {found} noise values")
    path.write_text(text)
