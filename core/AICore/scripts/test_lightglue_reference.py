"""Reject misleading successes in independent LightGlue comparisons."""

import unittest

import numpy as np

import run_lightglue_reference as reference


class LightGlueReferenceTests(unittest.TestCase):

    def setUp(self):
        self.indices = np.array([[0, 1], [1, 0]], dtype=np.int32)
        self.scores = np.array([0.8, 0.9], dtype=np.float32)
        self.expected = self.indices, self.scores

    def compare(self, actual):
        return reference.compare_matches(actual, self.expected, [2, 2])

    def test_reordered_matches_preserve_accuracy(self):
        metrics = self.compare((self.indices[::-1], self.scores[::-1]))
        self.assertEqual(metrics["precision"], 1)
        self.assertEqual(metrics["recall"], 1)
        self.assertEqual(metrics["max_score_error"], 0)

    def test_partial_matches_fail_recall_even_with_perfect_precision(self):
        metrics = self.compare((self.indices[:1], self.scores[:1]))
        self.assertEqual(metrics["precision"], 1)
        self.assertLess(metrics["recall"], 0.995)

    def test_score_drift_is_not_hidden_by_identical_indices(self):
        metrics = self.compare((self.indices, self.scores - 0.01))
        self.assertGreater(metrics["max_score_error"], 0.001)

    def test_invalid_indices_and_non_mutual_matches_fail(self):
        for indices in (self.indices * 0, self.indices - 1, self.indices + 2,
                        self.indices.astype(np.float32),
                        np.array([[0, 0], [0, 1]], dtype=np.int32),
                        np.array([[0, 0], [1, 0]], dtype=np.int32)):
            with self.subTest(indices=indices):
                with self.assertRaises(ValueError):
                    self.compare((indices, self.scores))

    def test_empty_nonfinite_and_out_of_range_scores_fail(self):
        with self.assertRaises(ValueError):
            self.compare((self.indices[:0], self.scores[:0]))
        for value in (float("nan"), float("inf"), -0.1, 1.1):
            scores = self.scores.copy()
            scores[0] = value
            for actual, expected in (((self.indices, scores), self.expected),
                                     (self.expected, (self.indices, scores))):
                with self.assertRaises(ValueError):
                    reference.compare_matches(actual, expected, [2, 2])


if __name__ == "__main__":
    unittest.main()
