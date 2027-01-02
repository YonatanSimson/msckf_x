"""The share of a recording that counts as dark."""

import unittest

from image_brightness import LIMITS, dark_images


class DarkShare(unittest.TestCase):
    def test_a_recording_between_the_limits_starts_bright(self) -> None:
        self.assertEqual(list(dark_images([20.0, 25.0], LIMITS)), [False, False])

    def test_it_stays_dark_until_it_is_clearly_bright(self) -> None:
        self.assertEqual(list(dark_images([10.0, 20.0, 30.0, 31.0], LIMITS)), [True, True, True, False])

    def test_it_stays_bright_until_it_is_clearly_dark(self) -> None:
        self.assertEqual(list(dark_images([80.0, 20.0, 15.0, 14.0], LIMITS)), [False, False, False, True])


if __name__ == "__main__":
    unittest.main()
