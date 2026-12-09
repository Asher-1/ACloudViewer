"""Regressions for independent ALIKED capture and comparison failures."""

from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

import run_aliked_reference as reference


class AlikedReferenceTests(unittest.TestCase):

    def setUp(self):
        self.points = np.array([[30, 10], [40, 20]], dtype=np.float32)
        self.descriptors = np.eye(2, 128, dtype=np.float32)
        self.features = self.points, self.descriptors

    def test_scan_order_does_not_change_matched_accuracy(self):
        reordered = self.points[::-1], self.descriptors[::-1]
        metrics = reference.compare_features(reordered, self.features)
        self.assertEqual(metrics["kpt_median_px"], 0)
        self.assertEqual(metrics["descriptor_cosine_median"], 1)

    def test_finite_plausible_outputs_do_not_establish_accuracy(self):
        actual = self.points + 1, self.descriptors[:, ::-1]
        metrics = reference.compare_features(actual, self.features)
        self.assertGreater(metrics["kpt_median_px"], 0.005)
        self.assertLess(metrics["descriptor_cosine_median"], 0.9996)

    def test_missing_or_mismatched_features_cannot_be_silently_dropped(self):
        partial = self.points[:1], self.descriptors[:1]
        empty = self.points[:0], self.descriptors[:0]
        for actual in (partial, empty):
            with self.subTest(count=len(actual[0])):
                with self.assertRaises(ValueError):
                    reference.compare_features(actual, self.features)

    def test_nonfinite_or_zero_norm_features_fail(self):
        for field in (0, 1):
            for value in (float("nan"), float("inf")):
                invalid = tuple(array.copy() for array in self.features)
                invalid[field][0, 0] = value
                for actual, expected in ((invalid, self.features),
                                         (self.features, invalid)):
                    with self.assertRaises(ValueError):
                        reference.compare_features(actual, expected)
        with self.assertRaises(ValueError):
            reference.compare_features((self.points, self.descriptors * 0),
                                       self.features)

    def test_capture_rejects_truncation_trailing_data_and_invalid_shapes(self):
        header = b"AKOUT01\0" + struct.pack("<IIII", 2, 128, 256, 256)
        data = header + self.points.tobytes() + self.descriptors.tobytes()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "native.bin"
            path.write_bytes(data)
            actual = reference.read_capture(path)
            for found, expected in zip(actual, self.features):
                np.testing.assert_array_equal(found, expected)
            for bad in (b"", data[:-1], data + b"x", data[:8] +
                        struct.pack("<IIII", 0xffffffff, 128, 256, 256),
                        data[:12] + struct.pack("<I", 64) + data[16:]):
                path.write_bytes(bad)
                with self.assertRaises(ValueError):
                    reference.read_capture(path)


if __name__ == "__main__":
    unittest.main()
