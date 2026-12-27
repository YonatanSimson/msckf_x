#!/usr/bin/env python3
"""COLMAP structure-from-motion on a Hilti 2026 run in the EuRoC layout
(python/hilti2026_to_euroc.py): a reference trajectory to check the
conversion and calibration against the LiDAR ground truth, and a baseline.

Keyframes (every STRIDE-th frame) of both fisheyes go into one rig, cam0 the
reference, with the Kalibr cam1-from-cam0 pose and fixed Kannala-Brandt
intrinsics (COLMAP's OPENCV_FISHEYE). COLMAP projects through x/z, so rays
more than 90 deg off the optical axis cannot be represented: features are
masked beyond MAX_THETA_DEG, and inside the dataset's OpenVINS masks (255 =
invalid there, 0 = invalid for COLMAP). Pipeline: feature_extractor,
rig_configurator, sequential_matcher with loop detection, mapper (intrinsics
and rig fixed). Writes <workspace>/{images, masks, rig_config.json,
image_list.txt, database.db, sparse/, model_txt/, cam0_tum.txt} where
cam0_tum.txt holds 't tx ty tz qx qy qz qw' (s) of T_world_cam0, the
convention of the ground truth groundtruth/<seq>.txt.

    python python/hilti2026_colmap.py RUN_DIR [--workspace DIR] [--stride N]

The workspace defaults to <MSCKF_DATA>/hilti2026/<seq>/colmap (SQLite on the
WSL disk, not on /mnt/c). The COLMAP binary is $COLMAP_BIN, default
~/work/colmap/build/src/colmap/exe/colmap.
"""

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np

from euroc_layout import link
from hilti2026_to_euroc import CAMERA_TOPICS, dataset_root, load_kalibr, sequence_name
from msckf_gates.common import data_dir, euroc_images, quat_to_R, quat_wxyz, run

MAX_THETA_DEG = 85.0
DEFAULT_STRIDE = 10  # 3 Hz keyframes from 30 Hz
VOCAB_TREE = "vocab_tree_faiss_flickr100K_words256K.bin"  # fetched by scripts/data/fetch_hilti2026.sh
FIXED_CALIBRATION = ["--Mapper.ba_refine_focal_length", "0", "--Mapper.ba_refine_principal_point", "0",
                     "--Mapper.ba_refine_extra_params", "0", "--Mapper.ba_refine_sensor_from_rig", "0"]  # fmt: skip


def colmap_bin() -> str:
    return os.environ.get("COLMAP_BIN", str(Path.home() / "work/colmap/build/src/colmap/exe/colmap"))


def default_workspace(run_dir: Path) -> Path:
    return data_dir() / "hilti2026" / sequence_name(run_dir) / "colmap"


def fisheye_params(cam: dict) -> list[float]:
    """OPENCV_FISHEYE parameters fx fy cx cy k1 k2 k3 k4 of a Kalibr pinhole-equidistant camera."""
    if (cam["camera_model"], cam["distortion_model"]) != ("pinhole", "equidistant"):
        raise ValueError(f"expected a pinhole-equidistant camera, got {cam['camera_model']}-{cam['distortion_model']}")
    return [float(x) for x in [*cam["intrinsics"], *cam["distortion_coeffs"]]]


def theta_mask(params: list[float], resolution: tuple[int, int], max_theta_deg: float) -> np.ndarray:
    """uint8 mask (255 = usable) of the pixels whose ray is within max_theta of the optical axis."""
    fx, fy, cx, cy, k1, k2, k3, k4 = params
    t = np.deg2rad(max_theta_deg)
    t2 = t * t
    theta_d = t * (1 + k1 * t2 + k2 * t2**2 + k3 * t2**3 + k4 * t2**4)
    w, h = resolution
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    inside = ((u - cx) / fx) ** 2 + ((v - cy) / fy) ** 2 <= theta_d**2
    return np.where(inside, 255, 0).astype(np.uint8)


def colmap_mask(openvins_mask: np.ndarray, params: list[float]) -> np.ndarray:
    """The dataset's mask (255 = invalid) combined with the field-of-view limit, in COLMAP's polarity."""
    h, w = openvins_mask.shape[:2]
    fov = theta_mask(params, (w, h), MAX_THETA_DEG)
    return np.where((openvins_mask == 0) & (fov == 255), 255, 0).astype(np.uint8)


def cam_from_rig(chain: dict) -> np.ndarray:
    """T_cam1_cam0 from the Kalibr T_cam_imu of both cameras."""
    T0 = np.array(chain["cam0"]["T_cam_imu"], dtype=np.float64)
    T1 = np.array(chain["cam1"]["T_cam_imu"], dtype=np.float64)
    return T1 @ np.linalg.inv(T0)


def rig_config(chain: dict) -> list[dict]:
    T = cam_from_rig(chain)
    cam0 = {"image_prefix": "cam0/", "ref_sensor": True}
    cam1 = {
        "image_prefix": "cam1/",
        "cam_from_rig_rotation": [float(x) for x in quat_wxyz(T[:3, :3])],
        "cam_from_rig_translation": [float(x) for x in T[:3, 3]],
    }
    for entry, cam in ((cam0, "cam0"), (cam1, "cam1")):
        entry["camera_model_name"] = "OPENCV_FISHEYE"
        entry["camera_params"] = fisheye_params(chain[cam])
    return [{"cameras": [cam0, cam1]}]


def keyframe_names(run_dir: Path, stride: int) -> list[str]:
    """Image names cam0/<t>.jpg, cam1/<t>.jpg of every stride-th frame both cameras recorded."""
    stamps = [{p.name for _, p in euroc_images(run_dir / "mav0" / cam)} for cam in CAMERA_TOPICS]
    common = sorted(stamps[0] & stamps[1], key=lambda n: int(Path(n).stem))
    return [f"{cam}/{n}" for n in common[::stride] for cam in CAMERA_TOPICS]


def write_masks(run_dir: Path, ws: Path, chain: dict, names: list[str]) -> None:
    """One mask per camera, linked as masks/<image name>.png for each image."""
    for cam in CAMERA_TOPICS:
        ov = cv2.imread(str(dataset_root(run_dir) / "masks" / f"mask_{cam}.png"), cv2.IMREAD_GRAYSCALE)
        if ov is None:
            raise FileNotFoundError(f"mask_{cam}.png missing; run scripts/data/fetch_hilti2026.sh")
        (ws / "masks" / cam).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(ws / "masks" / f"{cam}.png"), colmap_mask(ov, fisheye_params(chain[cam])))
    for n in names:
        link(ws / "masks" / f"{n.split('/')[0]}.png", ws / "masks" / f"{n}.png")


def prepare(run_dir: Path, ws: Path, stride: int) -> None:
    chain = load_kalibr(dataset_root(run_dir) / "calibration" / "kalibr_imucam_chain.yaml")
    (ws / "images").mkdir(parents=True, exist_ok=True)
    for cam in CAMERA_TOPICS:
        link(run_dir / "mav0" / cam / "data", ws / "images" / cam)
    names = keyframe_names(run_dir, stride)
    (ws / "image_list.txt").write_text("".join(f"{n}\n" for n in names))
    write_masks(run_dir, ws, chain, names)
    (ws / "rig_config.json").write_text(json.dumps(rig_config(chain), indent=2))


def reconstruct(ws: Path, vocab_tree: Path) -> None:
    c, db = colmap_bin(), ws / "database.db"
    log = ws / "logs"
    log.mkdir(exist_ok=True)
    db.unlink(missing_ok=True)
    run([c, "feature_extractor", "--database_path", db, "--image_path", ws / "images", "--image_list_path",
         ws / "image_list.txt", "--ImageReader.mask_path", ws / "masks", "--ImageReader.camera_model",
         "OPENCV_FISHEYE", "--ImageReader.single_camera_per_folder", "1"], log / "features.log")  # fmt: skip
    run([c, "rig_configurator", "--database_path", db, "--rig_config_path", ws / "rig_config.json"], log / "rig.log")
    run([c, "sequential_matcher", "--database_path", db, "--SequentialMatching.loop_detection", "1",
         "--SequentialMatching.vocab_tree_path", vocab_tree],
        log / "matching.log")  # fmt: skip
    (ws / "sparse").mkdir(exist_ok=True)
    run([c, "mapper", "--database_path", db, "--image_path", ws / "images", "--output_path", ws / "sparse",
         *FIXED_CALIBRATION], log / "mapper.log")  # fmt: skip


def largest_model(ws: Path) -> Path:
    models = [d for d in (ws / "sparse").iterdir() if (d / "images.bin").exists()]
    if not models:
        raise RuntimeError(f"COLMAP produced no model in {ws / 'sparse'}")
    return max(models, key=lambda d: (d / "images.bin").stat().st_size)


def image_headers(images_txt: Path) -> list[list[str]]:
    """Fields 'IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME' of each image in a COLMAP images.txt,
    whose lines alternate between this header and the image's 2D points."""
    lines = [ln for ln in images_txt.read_text().splitlines() if not ln.startswith("#")]
    return [header.split() for header in lines[::2]]


def registered_images(images_txt: Path) -> int:
    return len(image_headers(images_txt))


def read_cam0_poses(images_txt: Path) -> list[tuple[float, np.ndarray]]:
    """(t_s, T_world_cam0) of the cam0 images in a COLMAP images.txt."""
    poses = []
    for f in image_headers(images_txt):
        if not f[9].startswith("cam0/"):
            continue
        T = np.eye(4)
        T[:3, :3] = quat_to_R([float(x) for x in f[1:5]])
        T[:3, 3] = [float(x) for x in f[5:8]]
        poses.append((int(Path(f[9]).stem) * 1e-9, np.linalg.inv(T)))
    return sorted(poses, key=lambda p: p[0])


def write_tum(poses: list[tuple[float, np.ndarray]], out: Path) -> None:
    with open(out, "w") as f:
        f.write("# timestamp tx ty tz qx qy qz qw\n")
        for t, T in poses:
            w, x, y, z = quat_wxyz(T[:3, :3])
            f.write(f"{t:.9f} " + " ".join(f"{v:.9f}" for v in (*T[:3, 3], x, y, z, w)) + "\n")


def export(ws: Path) -> Path:
    """Converts the largest model to text and writes cam0_tum.txt; returns its path."""
    txt = ws / "model_txt"
    txt.mkdir(exist_ok=True)
    run([colmap_bin(), "model_converter", "--input_path", largest_model(ws), "--output_path", txt,
         "--output_type", "TXT"])  # fmt: skip
    out = ws / "cam0_tum.txt"
    write_tum(read_cam0_poses(txt / "images.txt"), out)
    return out


def mean_reprojection_error(ws: Path) -> float:
    """COLMAP model_analyzer's mean reprojection error (px) of the largest model."""
    res = run([colmap_bin(), "model_analyzer", "--path", largest_model(ws)], ws / "logs" / "analyzer.log")
    text = res + (ws / "logs" / "analyzer.log").read_text()
    for line in text.splitlines():
        if "Mean reprojection error" in line:
            return float(line.split(":")[-1].replace("px", "").strip())
    raise RuntimeError("model_analyzer printed no mean reprojection error")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--workspace", type=Path)
    ap.add_argument("--stride", type=int, default=DEFAULT_STRIDE)
    args = ap.parse_args()
    ws = args.workspace or default_workspace(args.run_dir)
    prepare(args.run_dir, ws, args.stride)
    reconstruct(ws, dataset_root(args.run_dir) / "colmap" / VOCAB_TREE)
    print(f"{export(ws)}: mean reprojection error {mean_reprojection_error(ws):.3f} px")


if __name__ == "__main__":
    main()
