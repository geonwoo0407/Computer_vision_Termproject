"""Check optimized channel operations against the original reduction formulas."""

import unittest

import cv2
import numpy as np

from desk import DeskChangeDetector


class DeskEquivalenceTests(unittest.TestCase):
    def test_chromaticity_matches_original_for_all_channel_sums(self):
        ramp = np.arange(256, dtype=np.uint8)
        blue, green = np.meshgrid(ramp, ramp)
        for red in (0, 1, 24, 25, 127, 254, 255):
            bgr = np.stack((blue, green, np.full_like(blue, red)), axis=2)
            values = bgr.astype(np.float32)
            expected = values / np.maximum(values.sum(axis=2, keepdims=True), 1.0)
            np.testing.assert_array_equal(DeskChangeDetector.chromaticity(bgr), expected)

    def test_observations_match_original_over_changes_and_clearing(self):
        rng = np.random.default_rng(42)
        reference = rng.integers(0, 256, (96, 160, 3), dtype=np.uint8)
        detector = DeskChangeDetector(reference)
        streak = np.zeros((96, 160), np.uint8)
        frames = [reference.copy() for _ in range(4)]
        changed = reference.copy()
        changed[20:60, 30:70] = (0, 0, 255)
        frames.extend(changed.copy() for _ in range(4))
        frames.extend(rng.integers(0, 256, reference.shape, dtype=np.uint8) for _ in range(5))
        frames.extend(reference.copy() for _ in range(4))
        for frame in frames:
            bgr = cv2.GaussianBlur(frame, (3, 3), 0)
            rgb_change = cv2.absdiff(detector.color, bgr).max(axis=2) >= 25
            values = bgr.astype(np.float32)
            chroma = values / np.maximum(values.sum(axis=2, keepdims=True), 1.0)
            color_change = np.abs(chroma - detector.chroma).max(axis=2) > 0.07
            evidence = rgb_change & color_change
            streak = np.where(evidence, np.minimum(streak + 1, 3), 0).astype(np.uint8)
            boxes = detector.regions(streak >= 3)
            expected = "object_candidate" if boxes else (
                "uncertain" if detector.regions(rgb_change) else "no_change")
            self.assertEqual(detector.observe(frame), (expected, boxes))
            np.testing.assert_array_equal(detector.streak, streak)


if __name__ == "__main__":
    unittest.main()
