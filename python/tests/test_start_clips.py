"""Choice and cutting of clips."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from start_clips import SPACING_S, choose, cut_clip, moments
from start_metrics import Poses


class StartClips(unittest.TestCase):
    def test_moments_tell_rest_from_motion(self) -> None:
        t = np.arange(0.0, 20.0, 0.01)
        x = np.maximum(t - 10.0, 0.0)
        truth = Poses(t, np.column_stack([x, 0 * x, 0 * x]), Rotation.identity(len(t)))

        found = moments(truth, 0.0, 18.0)

        self.assertEqual((min(found["still"]), max(found["still"])), (0.0, 9.0))
        self.assertEqual((min(found["moving"]), max(found["moving"])), (9.5, 17.5))

    def test_choice_is_repeatable_and_spaced(self) -> None:
        candidates = [("a", 0.5 * k) for k in range(100)]

        chosen = choose(candidates, 5, seed=1)

        self.assertEqual(chosen, choose(candidates, 5, seed=1))
        self.assertEqual(len(chosen), 5)
        self.assertGreaterEqual(min(np.diff([t for _, t in chosen])), SPACING_S)

    def test_a_clip_holds_only_its_images(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            source, clip = Path(d) / "source", Path(d) / "clip"
            for sensor in ("cam0/data", "imu0"):
                (source / "mav0" / sensor).mkdir(parents=True)
            stamps = [k * 10**9 for k in range(1, 6)]
            for s in stamps:
                (source / "mav0" / "cam0" / "data" / f"{s}.png").write_text("image")
            (source / "mav0" / "cam0" / "data.csv").write_text("#t,f\n" + "".join(f"{s},{s}.png\n" for s in stamps))
            (source / "mav0" / "imu0" / "data.csv").write_text("#t,w\n" + "".join(f"{s},0\n" for s in stamps))

            cut_clip(source, clip, (stamps[1], stamps[3]))

            images = sorted(p.name for p in (clip / "mav0" / "cam0" / "data").iterdir())
            self.assertEqual(images, [f"{s}.png" for s in stamps[1:4]])
            self.assertEqual((clip / "mav0" / "cam0" / "data" / images[0]).read_text(), "image")


if __name__ == "__main__":
    unittest.main()
