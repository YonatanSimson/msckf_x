"""Do feature tracks drift, and are they lost while still in view? Scored with ground-truth camera poses.

Drift: the distance of a feature from the epipolar line of its first sighting. A static point stays on the line however
deep it is, so distance that grows with age is drift. It sees one of the two directions, and it includes the error of
the ground-truth poses. That part is the same for every tracker, so compare trackers at the same age.

Loss: the ground-truth rotation predicts where each feature goes in the next image. A feature predicted inside the
image but absent from it was lost in view. Occlusion counts as a loss too, the same for every tracker.
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from first_update_check import Camera, camera_poses, load_camera
from msckf_gates.common import euroc_images

MIN_BASELINE_M = 0.1  # shorter ones leave the epipolar line undefined
BORDER_PX = 30.0  # room for the motion that the rotation does not explain


@dataclass(frozen=True)
class Tracks:
    """One row per observation, sorted by track and image."""

    track: np.ndarray
    image: np.ndarray  # index into the poses
    uv: np.ndarray


@dataclass(frozen=True)
class Drift:
    age: np.ndarray  # images since the first sighting
    error_px: np.ndarray


@dataclass(frozen=True)
class Loss:
    speed_px: np.ndarray  # predicted motion to the next image
    lost: np.ndarray
    regained: np.ndarray  # lost, but the track comes back later


def load_tracks(tracks_csv: Path) -> tuple[np.ndarray, Tracks]:
    """Image times in ns, and the tracks. OKVIS2 can match two keypoints of an image to a landmark: the first counts."""
    t_ns, track = np.loadtxt(tracks_csv, delimiter=",", skiprows=1, usecols=(1, 2), dtype=np.int64, unpack=True)
    uv = np.loadtxt(tracks_csv, delimiter=",", skiprows=1, usecols=(3, 4))
    times, image = np.unique(t_ns, return_inverse=True)
    first = np.unique(np.column_stack([track, image]), axis=0, return_index=True)[1]  # sorted by track, then image
    return times, Tracks(track[first], image[first], uv[first])


def missing_images(tracks_csv: Path, euroc: Path) -> float:
    """Share of the sequence's images without any feature: an incomplete export has many."""
    times = np.unique(np.loadtxt(tracks_csv, delimiter=",", skiprows=1, usecols=1, dtype=np.int64))
    return 1.0 - len(times) / len(euroc_images(euroc / "mav0" / "cam0"))


def within_truth(tracks: Tracks, times: np.ndarray, truth_ns: tuple[int, int]) -> Tracks:
    """The observations made while there is ground truth."""
    t = times[tracks.image]
    keep = (t >= truth_ns[0]) & (t <= truth_ns[1])
    return Tracks(tracks.track[keep], tracks.image[keep], tracks.uv[keep])


def first_rows(track: np.ndarray) -> np.ndarray:
    """For every row, the row of its track's first observation."""
    return np.searchsorted(track, track, side="left")


def drift_per_observation(
    tracks: Tracks, camera: Camera, poses: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Age, distance from the epipolar line in px and image index, where the camera moved enough since the start."""
    first = first_rows(tracks.track)
    rays = camera.normalized(tracks.uv)
    here_from_first = np.linalg.inv(poses[tracks.image]) @ poses[tracks.image[first]]
    baseline = here_from_first[:, :3, 3]
    rotated = np.einsum("nij,nj->ni", here_from_first[:, :3, :3], rays[first])
    line = np.cross(baseline, rotated)
    usable = np.linalg.norm(baseline, axis=1) > MIN_BASELINE_M
    distance = np.abs(np.sum(line * rays, axis=1)[usable]) / np.linalg.norm(line[usable, :2], axis=1)
    age = tracks.image - tracks.image[first]
    return age[usable], camera.K[0, 0] * distance, tracks.image[usable]


def epipolar_drift(tracks: Tracks, camera: Camera, poses: np.ndarray) -> Drift:
    age, distance, _ = drift_per_observation(tracks, camera, poses)
    return Drift(age, distance)


def predicted_pixels(tracks: Tracks, camera: Camera, poses: np.ndarray) -> np.ndarray:
    """Where the rotation to the next image moves each feature; NaN behind the camera."""
    rays = camera.normalized(tracks.uv)
    R_next = poses[np.minimum(tracks.image + 1, len(poses) - 1), :3, :3]
    turned = np.einsum("nji,njk,nk->ni", R_next, poses[tracks.image, :3, :3], rays)
    uv = cv2.projectPoints(turned, np.zeros(3), np.zeros(3), camera.K, camera.distortion)[0].reshape(-1, 2)
    uv[turned[:, 2] <= 0.0] = np.nan
    return uv


def losses_in_view(tracks: Tracks, predicted: np.ndarray, size: tuple[int, int]) -> Loss:
    """Losses among the features predicted inside an image of this (width, height)."""
    inside = np.all((predicted > BORDER_PX) & (predicted < np.array(size) - BORDER_PX), axis=1)
    judged = inside & (tracks.image < tracks.image.max())
    survives = np.zeros(len(tracks.track), dtype=bool)
    survives[:-1] = (tracks.track[1:] == tracks.track[:-1]) & (tracks.image[1:] == tracks.image[:-1] + 1)
    speed = np.linalg.norm(predicted - tracks.uv, axis=1)
    continues = np.append(tracks.track[1:] == tracks.track[:-1], False)
    return Loss(speed[judged], ~survives[judged], (continues & ~survives)[judged])


def score_tracks(tracks_csv: Path, euroc: Path, size: tuple[int, int]) -> tuple[Drift, Loss]:
    camera = load_camera(euroc)
    times, tracks = load_tracks(tracks_csv)
    truth = np.loadtxt(euroc / "mav0/state_groundtruth_estimate0/data.csv", delimiter=",", usecols=0, dtype=np.int64)
    tracks = within_truth(tracks, times, (int(truth[0]), int(truth[-1])))
    poses = camera_poses(euroc, camera, np.minimum(times, truth[-1]))
    return epipolar_drift(tracks, camera, poses), losses_in_view(tracks, predicted_pixels(tracks, camera, poses), size)
