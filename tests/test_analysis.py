"""Guard subgroup metrics against absent-class and denominator mistakes."""

import unittest

import numpy as np
import pandas as pd

from src.analyze_baseline import bucket_metrics, confusion_pairs


class AnalysisTests(unittest.TestCase):
    def test_bucket_accuracy_and_balanced_accuracy_differ_and_absent_class_is_named(self):
        rows = pd.DataFrame({
            "words": [20, 20, 20, 20],
            "true_model": ["a", "a", "a", "b"],
            "predicted_model": ["a", "a", "a", "c"],
            "correct": [True, True, True, False],
        })
        result = bucket_metrics(rows, ["a", "b", "c"]).iloc[0]
        self.assertEqual(result["rows"], 4)
        self.assertEqual(result["accuracy"], 0.75)
        self.assertEqual(result["balanced_accuracy_present_classes"], 0.5)
        self.assertEqual(result["classes_present"], 2)
        self.assertEqual(result["absent_classes"], "c")

    def test_length_boundaries_partition_rows_once_and_empty_bucket_is_undefined(self):
        words = [49, 50, 99, 100, 149, 150, 199, 200]
        rows = pd.DataFrame({"words": words, "true_model": "a", "predicted_model": "a", "correct": True})
        result = bucket_metrics(rows, ["a"])
        self.assertEqual(result["rows"].tolist(), [1, 2, 2, 2, 1])
        self.assertEqual(result["rows"].sum(), len(rows))
        empty = bucket_metrics(rows.iloc[:1], ["a"]).iloc[1]
        self.assertEqual(empty["rows"], 0)
        self.assertTrue(pd.isna(empty["balanced_accuracy_present_classes"]))
        self.assertEqual(empty["absent_classes"], "a")

    def test_confused_pair_counts_sum_directions_and_exclude_correct_predictions(self):
        matrix = np.array([[100, 7, 1], [4, 90, 2], [3, 6, 80]])
        result = confusion_pairs(matrix, ["a", "b", "c"])
        first = result.iloc[0]
        self.assertEqual((first["model_a"], first["model_b"]), ("a", "b"))
        self.assertEqual(first["total_errors"], 11)
        self.assertEqual(first["a_to_b"], 7)
        self.assertEqual(first["b_to_a"], 4)
        self.assertEqual(result["total_errors"].sum(), matrix.sum() - matrix.trace())


if __name__ == "__main__":
    unittest.main()
