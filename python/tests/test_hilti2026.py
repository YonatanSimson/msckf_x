"""Tests for the Hilti 2026 converter (python/hilti2026_to_euroc.py) and its
COLMAP pipeline (python/hilti2026_colmap.py): frames, masks, rig and I/O.

cd python && python -m unittest discover tests
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from euroc_layout import rigid
from hilti2026_colmap import cam_from_rig, colmap_mask, keyframe_names, read_cam0_poses, rig_config, theta_mask
from hilti2026_to_euroc import dataset_root, imu_poses, load_kalibr, sequence_name
from msckf_gates.common import quat_to_R, quat_wxyz

KB_PARAMS = [400.0, 400.0, 700.0, 680.0, 0.0, 0.0, 0.0, 0.0]


def random_pose(rng: np.random.Generator) -> np.ndarray:
    q = rng.normal(size=4)
    return rigid(q / np.linalg.norm(q), rng.normal(size=3))


def tum_row(t_s: float, T: np.ndarray) -> np.ndarray:
    w, x, y, z = quat_wxyz(T[:3, :3])
    return np.array([t_s, *T[:3, 3], x, y, z, w])


def kalibr_cam(T_cam_imu: np.ndarray) -> dict:
    return {"T_cam_imu": T_cam_imu.tolist(), "camera_model": "pinhole", "distortion_model": "equidistant",
            "intrinsics": KB_PARAMS[:4], "distortion_coeffs": KB_PARAMS[4:]}  # fmt: skip


def write_cam_csv(cam_dir: Path, stamps: list[int]) -> None:
    cam_dir.mkdir(parents=True)
    (cam_dir / "data.csv").write_text("#timestamp [ns],filename\n" + "".join(f"{t},{t}.jpg\n" for t in stamps))


class RunPathTest(unittest.TestCase):
    def test_sequence_name_joins_floor_date_and_run(self):
        run = Path("/d/hilti2026/data/floor_UG1/2025-12-02/run_2")

        self.assertEqual(sequence_name(run), "floor_UG1_2025-12-02_run_2")

    def test_dataset_root_is_above_data(self):
        self.assertEqual(dataset_root(Path("/d/hilti2026/data/floor_1/2025-05-05/run_1")), Path("/d/hilti2026"))


class KalibrTest(unittest.TestCase):
    def test_opencv_yaml_header_is_skipped(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "chain.yaml"
            path.write_text("%YAML:1.0 # comment\ncam0:\n  resolution: [1472, 1440]\n")

            chain = load_kalibr(path)

        self.assertEqual(chain["cam0"]["resolution"], [1472, 1440])


class ImuPosesTest(unittest.TestCase):
    def test_identity_extrinsic_keeps_pose_and_reorders_to_wxyz(self):
        row = np.array([10000.5, 1.0, 2.0, 3.0, 0.0, 0.0, np.sin(0.3), np.cos(0.3)])

        gt = imu_poses(row[None, :], np.eye(4), 0.0)

        np.testing.assert_allclose(gt[0], [10000.5e9, 1.0, 2.0, 3.0, np.cos(0.3), 0.0, 0.0, np.sin(0.3)], atol=1e-9)

    def test_imu_pose_is_cam0_pose_times_cam0_from_imu(self):
        rng = np.random.default_rng(3)
        T_map_cam0, T_cam0_imu = random_pose(rng), random_pose(rng)

        gt = imu_poses(tum_row(1.0, T_map_cam0)[None, :], T_cam0_imu, 0.0)[0]

        expected = T_map_cam0 @ T_cam0_imu
        np.testing.assert_allclose(gt[1:4], expected[:3, 3], atol=1e-9)
        np.testing.assert_allclose(quat_to_R(gt[4:8]), expected[:3, :3], atol=1e-9)

    def test_timestamps_move_to_the_imu_clock(self):
        row = np.array([10000.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])

        gt = imu_poses(row[None, :], np.eye(4), -0.0065)

        self.assertEqual(gt[0, 0], 9999.9935e9)


class MaskTest(unittest.TestCase):
    def test_theta_mask_radius_is_focal_times_theta_without_distortion(self):
        mask = theta_mask(KB_PARAMS, (1400, 1360), 60.0)

        r = 400.0 * np.deg2rad(60.0)
        self.assertEqual(mask[680, int(700 + r - 1)], 255)
        self.assertEqual(mask[680, int(700 + r + 1)], 0)

    def test_colmap_mask_inverts_openvins_polarity(self):
        openvins = np.zeros((1360, 1400), np.uint8)
        openvins[:, :700] = 255

        mask = colmap_mask(openvins, KB_PARAMS)

        self.assertEqual(mask[680, 600], 0)
        self.assertEqual(mask[680, 800], 255)


class RigTest(unittest.TestCase):
    def test_cam_from_rig_maps_cam0_points_to_cam1(self):
        rng = np.random.default_rng(5)
        T0, T1 = random_pose(rng), random_pose(rng)
        p_imu = np.array([0.3, -0.2, 1.0, 1.0])

        T = cam_from_rig({"cam0": {"T_cam_imu": T0}, "cam1": {"T_cam_imu": T1}})

        np.testing.assert_allclose(T @ (T0 @ p_imu), T1 @ p_imu, atol=1e-12)

    def test_rig_config_gives_cam1_rotation_as_wxyz(self):
        T1 = rigid([0.0, 0.0, np.sin(0.2), np.cos(0.2)], [0.1, 0.0, 0.0])

        rig = rig_config({"cam0": kalibr_cam(np.eye(4)), "cam1": kalibr_cam(T1)})[0]["cameras"]

        np.testing.assert_allclose(rig[1]["cam_from_rig_rotation"], [np.cos(0.2), 0, 0, np.sin(0.2)], atol=1e-12)
        self.assertEqual(rig[0]["camera_params"], KB_PARAMS)


class KeyframeTest(unittest.TestCase):
    def test_keyframes_take_every_stride_th_frame_both_cameras_have(self):
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            write_cam_csv(run / "mav0" / "cam0", [10, 20, 30, 40, 50])
            write_cam_csv(run / "mav0" / "cam1", [10, 20, 40, 50])

            names = keyframe_names(run, 2)

        self.assertEqual(names, ["cam0/10.jpg", "cam1/10.jpg", "cam0/40.jpg", "cam1/40.jpg"])


class ColmapPosesTest(unittest.TestCase):
    def test_cam0_pose_is_inverse_of_cam_from_world(self):
        rng = np.random.default_rng(7)
        T_cam_world = random_pose(rng)
        q, t = quat_wxyz(T_cam_world[:3, :3]), T_cam_world[:3, 3]
        header = " ".join(str(x) for x in (1, *q, *t, 1))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "images.txt"
            path.write_text(f"# header\n{header} cam0/2000000000.jpg\n\n{header} cam1/2000000000.jpg\n1 2 3\n")

            poses = read_cam0_poses(path)

        self.assertEqual(len(poses), 1)
        self.assertAlmostEqual(poses[0][0], 2.0)
        np.testing.assert_allclose(poses[0][1], np.linalg.inv(T_cam_world), atol=1e-9)


if __name__ == "__main__":
    unittest.main()
