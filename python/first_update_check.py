"""Checks the tracks of one filter window against the ground-truth motion.

For every track seen in the window's images: its pixel motion, the same with the
ground-truth rotation taken out, its true parallax, and the reprojection error
of the point triangulated from ground-truth poses. A good track has a small
reprojection error, an outlier a large one. Before the ground truth starts, its
first pose is held: use it on sequences that start at rest.

  python python/first_update_check.py EUROC_DIR TRACKS_CSV --end T_NS [--images 13]
"""

import argparse
import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation, Slerp

OUTLIER_PX = 3.0


@dataclass(frozen=True)
class Camera:
    K: np.ndarray
    distortion: np.ndarray
    T_BC: np.ndarray

    def normalized(self, uv: np.ndarray) -> np.ndarray:
        points = cv2.undistortPoints(uv.reshape(-1, 1, 2), self.K, self.distortion).reshape(-1, 2)
        return np.column_stack([points, np.ones(len(points))])


def load_camera(euroc: Path) -> Camera:
    text = (euroc / "mav0/cam0/sensor.yaml").read_text().replace("%YAML:1.0", "")
    d = yaml.safe_load(text)
    fu, fv, cu, cv = d["intrinsics"]
    K = np.array([[fu, 0.0, cu], [0.0, fv, cv], [0.0, 0.0, 1.0]])
    return Camera(K, np.array(d["distortion_coefficients"]), np.array(d["T_BS"]["data"]).reshape(4, 4))


def camera_poses(euroc: Path, camera: Camera, t_ns: np.ndarray) -> np.ndarray:
    """Ground-truth camera poses (n x 4 x 4), the first one held before it starts."""
    gt = np.loadtxt(euroc / "mav0/state_groundtruth_estimate0/data.csv", delimiter=",", comments="#")
    t = np.clip((t_ns - gt[0, 0]) * 1e-9, 0.0, None)
    t_gt = (gt[:, 0] - gt[0, 0]) * 1e-9
    T = np.tile(np.eye(4), (len(t), 1, 1))
    T[:, :3, :3] = Slerp(t_gt, Rotation.from_quat(gt[:, [5, 6, 7, 4]]))(t).as_matrix()
    T[:, :3, 3] = np.stack([np.interp(t, t_gt, gt[:, k]) for k in (1, 2, 3)], axis=1)
    return T @ camera.T_BC


def window_tracks(tracks_csv: Path, end_ns: int, images: int) -> tuple[np.ndarray, dict[str, dict[int, np.ndarray]]]:
    """Times of the window's images, and per track its pixel at each of them."""
    rows = [(int(r["t_ns"]), r["track"], float(r["u"]), float(r["v"])) for r in csv.DictReader(open(tracks_csv))]
    times = np.array(sorted({r[0] for r in rows if r[0] <= end_ns})[-images:])
    index = {int(t): i for i, t in enumerate(times)}
    tracks: dict[str, dict[int, np.ndarray]] = defaultdict(dict)
    for t, track, u, v in rows:
        if t in index:
            tracks[track][index[t]] = np.array([u, v])
    return times, tracks


def triangulate(rays: np.ndarray, poses_inv: np.ndarray) -> np.ndarray:
    """Homogeneous point closest to the rays (linear least squares)."""
    rows = [ray[:2, None] * P[2] - P[:2] for ray, P in zip(rays, poses_inv)]
    return np.linalg.svd(np.concatenate(rows))[2][-1]


def largest_angle_deg(rays: np.ndarray) -> float:
    unit = rays / np.linalg.norm(rays, axis=1, keepdims=True)
    return float(np.degrees(np.arccos(np.clip(unit @ unit.T, -1.0, 1.0)).max()))


def check_track(camera: Camera, poses: np.ndarray, observed: dict[int, np.ndarray]) -> list[float]:
    """Pixel motion, the same without rotation, true parallax (deg), reprojection RMS (px)."""
    seen = sorted(observed)
    uv = np.array([observed[i] for i in seen])
    T, T_inv, focal = poses[seen], np.linalg.inv(poses[seen])[:, :3], camera.K[0, 0]
    rays = camera.normalized(uv)
    unrotated = np.einsum("nij,nj->ni", T[:, :3, :3], rays) @ T[0, :3, :3]
    unrotated = unrotated / unrotated[:, 2:]
    X = triangulate(rays, T_inv)
    projected = T_inv @ X
    error = focal * (projected[:, :2] / projected[:, 2:] - rays[:, :2])
    return [
        float(np.linalg.norm(uv - uv[0], axis=1).max()),
        float(focal * np.linalg.norm(unrotated - unrotated[0], axis=1).max()),
        largest_angle_deg(X[:3] / X[3] - T[:, :3, 3]),
        float(np.sqrt(np.mean(np.sum(error**2, axis=1)))),
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("euroc", type=Path)
    ap.add_argument("tracks", type=Path)
    ap.add_argument("--end", type=int, required=True, help="time of the window's last image, ns")
    ap.add_argument("--images", type=int, default=13)
    args = ap.parse_args()
    camera = load_camera(args.euroc)
    times, tracks = window_tracks(args.tracks, args.end, args.images)
    poses = camera_poses(args.euroc, camera, times)
    moved = np.linalg.norm(poses[:, :3, 3] - poses[0, :3, 3], axis=1).max()
    turned = np.degrees(max((Rotation.from_matrix(poses[0, :3, :3].T @ p[:3, :3])).magnitude() for p in poses))
    kept = [v for v in tracks.values() if len(v) >= 3]
    result = np.array([check_track(camera, poses, v) for v in kept])
    print(f"window {(times[-1] - times[0]) * 1e-9:.2f} s, camera moved {1e3 * moved:.0f} mm, turned {turned:.2f} deg")
    print(f"{len(kept)} tracks of 3 images or more; median and 90th, 100th percentile:")
    names = ["pixel motion, px", "without rotation, px", "true parallax, deg", "reprojection RMS, px"]
    for name, column in zip(names, result.T):
        print(f"  {name:<22} {np.median(column):8.3f} {np.quantile(column, 0.9):8.3f} {column.max():8.3f}")
    print(f"  outliers (reprojection RMS over {OUTLIER_PX:g} px): {np.sum(result[:, 3] > OUTLIER_PX)}")


if __name__ == "__main__":
    main()
