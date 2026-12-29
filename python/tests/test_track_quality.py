import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from first_update_check import Camera
from msckf_gates.reference_tracks import convert_visloc_dump, mono_config
from msckf_gates.track_quality import (
    Tracks,
    epipolar_drift,
    load_tracks,
    losses_in_view,
    predicted_pixels,
    within_truth,
)

CAMERA = Camera(np.array([[400.0, 0.0, 320.0], [0.0, 400.0, 240.0], [0.0, 0.0, 1.0]]), np.zeros(4), np.eye(4))
IMAGES = 6


def moving_poses() -> np.ndarray:
    """0.2 m to the right and 1 deg about the vertical per image."""
    T = np.tile(np.eye(4), (IMAGES, 1, 1))
    T[:, 0, 3] = 0.2 * np.arange(IMAGES)
    T[:, :3, :3] = Rotation.from_rotvec(np.outer(np.radians(np.arange(IMAGES)), [0.0, 1.0, 0.0])).as_matrix()
    return T


def track_of(point: np.ndarray, poses: np.ndarray) -> Tracks:
    seen = np.array([(np.linalg.inv(T) @ np.append(point, 1.0))[:3] for T in poses])
    uv = seen[:, :2] / seen[:, 2:] * 400.0 + np.array([320.0, 240.0])
    return Tracks(np.zeros(len(poses), dtype=int), np.arange(len(poses)), uv)


class EpipolarDrift(unittest.TestCase):
    def test_static_point_does_not_drift(self) -> None:
        poses = moving_poses()
        drift = epipolar_drift(track_of(np.array([0.3, 0.2, 4.0]), poses), CAMERA, poses)
        np.testing.assert_allclose(drift.error_px, 0.0, atol=1e-6)
        np.testing.assert_array_equal(drift.age, np.arange(1, IMAGES))

    def test_drift_across_the_line_grows_with_age(self) -> None:
        poses = moving_poses()
        tracks = track_of(np.array([0.3, 0.2, 4.0]), poses)
        tracks.uv[:, 1] += 0.5 * np.arange(IMAGES)
        drift = epipolar_drift(tracks, CAMERA, poses)
        np.testing.assert_allclose(drift.error_px, 0.5 * drift.age, rtol=0.05)


class LossesInView(unittest.TestCase):
    def test_rotation_predicts_a_far_point(self) -> None:
        poses = moving_poses()
        tracks = track_of(np.array([0.0, 0.0, 1e6]), poses)
        predicted = predicted_pixels(tracks, CAMERA, poses)
        np.testing.assert_allclose(predicted[:-1], tracks.uv[1:], atol=0.01)

    def test_only_features_predicted_inside_count(self) -> None:
        tracks = Tracks(np.array([0, 0, 1, 2, 3]), np.array([0, 1, 0, 0, 1]), np.full((5, 2), 100.0))
        predicted = np.array([[100.0, 100.0], [100.0, 100.0], [110.0, 100.0], [-5.0, 100.0], [100.0, 100.0]])
        loss = losses_in_view(tracks, predicted, (640, 480))
        np.testing.assert_array_equal(loss.lost, [False, True])
        np.testing.assert_allclose(loss.speed_px, [0.0, 10.0])

    def test_a_track_that_pauses_is_regained(self) -> None:
        tracks = Tracks(np.array([0, 0, 1]), np.array([0, 2, 0]), np.full((3, 2), 100.0))
        loss = losses_in_view(tracks, tracks.uv, (640, 480))
        np.testing.assert_array_equal(loss.lost, [True, True])
        np.testing.assert_array_equal(loss.regained, [True, False])


class MonoConfig(unittest.TestCase):
    def test_keeps_one_camera_and_the_other_settings(self) -> None:
        shipped = (
            "cameras:\n     - {T_SC: [1],\n     - {T_SC: [2],\n# additional camera parameters\nsync_cameras: [0, 1]\n"
        )
        self.assertEqual(
            mono_config(shipped),
            "cameras:\n     - {T_SC: [1],\n# additional camera parameters\nsync_cameras: [0]\n",
        )


class LoadTracks(unittest.TestCase):
    def test_a_track_counts_once_per_image(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "tracks.csv"
            path.write_text("frame,t_ns,track,u,v\n1,200,7,3,3\n0,100,7,1,1\n0,100,7,2,2\n0,100,5,9,9\n")

            times, tracks = load_tracks(path)

        np.testing.assert_array_equal(times, [100, 200])
        np.testing.assert_array_equal(tracks.track, [5, 7, 7])
        np.testing.assert_array_equal(tracks.image, [0, 0, 1])
        np.testing.assert_array_equal(tracks.uv[:, 0], [9.0, 1.0, 3.0])

    def test_observations_without_ground_truth_are_left_out(self) -> None:
        tracks = Tracks(np.array([1, 1, 1]), np.array([0, 1, 2]), np.zeros((3, 2)))
        kept = within_truth(tracks, np.array([100, 200, 300]), (150, 300))
        np.testing.assert_array_equal(kept.image, [1, 2])


class ConvertVislocDump(unittest.TestCase):
    def test_columns_are_renamed_and_the_camera_dropped(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            dump, tracks = Path(folder) / "dump.csv", Path(folder) / "tracks.csv"
            dump.write_text("frame_id,timestamp_ns,camera_id,track_id,x,y\n3,1403636579763555584,0,7,1.25,2.50\n")

            convert_visloc_dump(dump, tracks)

            self.assertEqual(tracks.read_text(), "frame,t_ns,track,u,v\n3,1403636579763555584,7,1.25,2.50\n")


if __name__ == "__main__":
    unittest.main()
