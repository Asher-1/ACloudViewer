"""DeepLSD capture integrity and independent numeric acceptance regressions."""

from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

import run_deeplsd_reference as reference


class DeepLsdReferenceTests(unittest.TestCase):

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "capture.bin"
        self.fields = np.full((2, 8, 9), 0.5, dtype="<f4")
        self.data = (b"DLSDREF1" + struct.pack("<III", 1, 9, 8) +
                     bytes(range(72)) + self.fields.tobytes())

    def test_exact_fields_pass_with_physical_units(self):
        self.path.write_bytes(self.data)
        gray, fields = reference.read_capture(self.path)
        self.assertEqual(gray.shape, (8, 9))
        np.testing.assert_array_equal(fields, self.fields)
        metrics = reference.compare_fields(fields, self.fields)
        self.assertEqual(metrics["accuracy_pass"], 1)
        self.assertEqual(metrics["angle_radian_mae"], 0)
        self.assertEqual(metrics["distance_pixel_mae"], 0)

    def test_truncated_extra_or_unbounded_capture_is_rejected(self):
        for data in (self.data[:-1], self.data + b"x", b"",
                     b"DLSDREF1" + struct.pack("<III", 1, 1000000, 8)):
            with self.subTest(length=len(data)):
                self.path.write_bytes(data)
                with self.assertRaises(ValueError):
                    reference.read_capture(self.path)

    def test_nonfinite_reference_and_candidate_are_rejected(self):
        invalid = self.fields.copy()
        invalid[0, 1, 1] = np.nan
        for actual, expected in ((invalid, self.fields), (self.fields,
                                                          invalid)):
            with self.assertRaises(ValueError):
                reference.compare_fields(actual, expected)

    def test_shapes_cannot_be_broadcast_to_hide_missing_values(self):
        with self.assertRaises(ValueError):
            reference.compare_fields(self.fields[:, :1], self.fields)

    def test_finite_nonempty_fields_do_not_establish_accuracy(self):
        actual = self.fields.copy()
        actual[0] += 0.2
        self.assertEqual(
            reference.compare_fields(actual, self.fields)["accuracy_pass"], 0)
        actual = self.fields.copy()
        actual[1] += 0.01
        metrics = reference.compare_fields(actual, self.fields)
        self.assertGreater(metrics["angle_radian_mae"], 0.01)
        self.assertEqual(metrics["accuracy_pass"], 0)

    def test_out_of_range_normalized_angle_is_rejected(self):
        invalid = self.fields.copy()
        invalid[1, 0, 0] = 1.1
        self.path.write_bytes(self.data[:92] + invalid.tobytes())
        with self.assertRaises(ValueError):
            reference.read_capture(self.path)

    def test_line_orientation_error_is_periodic_like_upstream_loss(self):
        actual, expected = self.fields.copy(), self.fields.copy()
        actual[1], expected[1] = 0, 1
        metrics = reference.compare_fields(actual, expected)
        self.assertEqual(metrics["angle_radian_mae"], 0)
        self.assertEqual(metrics["accuracy_pass"], 1)
        actual[1], expected[1] = 0.001, 0.999
        metrics = reference.compare_fields(actual, expected)
        self.assertLess(metrics["angle_radian_mae"], 0.01)
        self.assertEqual(metrics["accuracy_pass"], 1)
        actual[1] = 0.01
        metrics = reference.compare_fields(actual, expected)
        self.assertGreater(metrics["angle_radian_mae"], 0.01)
        self.assertEqual(metrics["accuracy_pass"], 0)

    def test_invalid_orientations_cannot_wrap_into_passing_errors(self):
        for angle in (-0.1, 1.1):
            invalid = self.fields.copy()
            invalid[1] = angle
            for actual, expected in ((invalid, self.fields), (self.fields,
                                                              invalid)):
                with self.assertRaises(ValueError):
                    reference.compare_fields(actual, expected)


if __name__ == "__main__":
    unittest.main()
