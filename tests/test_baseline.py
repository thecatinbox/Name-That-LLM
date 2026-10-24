"""Fold persistence, held-out preprocessing and decision-score alignment checks."""

from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from contextlib import redirect_stdout

import numpy as np
import pandas as pd

from src.baseline import aligned_decision_scores, build_pipeline, evaluate_oof
from src.data import PROJECT_ROOT
from src.folds import load_or_create_folds


class BaselineTests(unittest.TestCase):
    def setUp(self):
        self.labels = ["alpha", "bravo", "charlie"]
        self.markers = {f"p{prompt}": "zqx" + chr(97 + prompt) * 5 + "qzx" for prompt in range(6)}
        self.train = pd.DataFrame([
            {
                "id": f"id-{prompt}-{label}", "prompt_id": f"p{prompt}", "model": label,
                "text": f"shared passage words writer {label} {self.markers[f'p{prompt}']}",
            }
            for prompt in range(6) for label in self.labels
        ], dtype="string")
        self.config = json.loads((PROJECT_ROOT / "configs" / "baseline.json").read_text(encoding="utf-8"))
        self.config["class_labels"] = self.labels
        self.config["features"]["char"]["max_features"] = 2000
        self.config["features"]["word"]["max_features"] = 1000

    def test_saved_folds_reuse_ids_after_training_row_reorder(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "folds.csv"
            original, metadata, _ = load_or_create_folds(self.train, path, self.labels)
            original_bytes = path.read_bytes()
            original_mtime = path.stat().st_mtime_ns
            reordered = self.train.sample(frac=1, random_state=31).reset_index(drop=True)
            reused, reused_metadata, summaries = load_or_create_folds(reordered, path, self.labels)
            pd.testing.assert_series_equal(
                original.set_index("id")["fold"].sort_index(),
                reused.set_index("id")["fold"].sort_index(),
            )
            self.assertEqual(reused["id"].tolist(), reordered["id"].tolist())
            self.assertEqual(metadata, reused_metadata)
            self.assertEqual(path.read_bytes(), original_bytes)
            self.assertEqual(path.stat().st_mtime_ns, original_mtime)
            self.assertTrue(all(item["overlapping_prompts"] == 0 for item in summaries))

    def test_changed_content_and_assignment_tampering_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "folds.csv"
            load_or_create_folds(self.train, path, self.labels)
            changed = self.train.copy()
            changed.loc[0, "text"] += " changed"
            with self.assertRaisesRegex(ValueError, "content changed"):
                load_or_create_folds(changed, path, self.labels)
            path.write_bytes(path.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_or_create_folds(self.train, path, self.labels)

    def test_partial_fold_artifact_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "folds.csv"
            path.write_text("incomplete", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "must exist together"):
                load_or_create_folds(self.train, path, self.labels)

    def test_decision_scores_are_reordered_by_exact_label(self):
        fake = SimpleNamespace(
            named_steps={"classifier": SimpleNamespace(classes_=np.array(["charlie", "alpha", "bravo"]))},
            decision_function=lambda texts: np.array([[3.0, 1.0, 2.0], [6.0, 4.0, 5.0]]),
        )
        result = aligned_decision_scores(fake, pd.Series(["first", "second"]), self.labels)
        np.testing.assert_array_equal(result, [[1, 2, 3], [4, 5, 6]])

    def test_oof_is_exactly_once_and_held_out_vocabulary_is_unseen(self):
        fitted_pipelines = []

        def record_pipeline(config):
            pipeline = build_pipeline(config)
            fitted_pipelines.append(pipeline)
            return pipeline

        with tempfile.TemporaryDirectory() as temporary:
            folds, _, _ = load_or_create_folds(self.train, Path(temporary) / "folds.csv", self.labels)
            with patch("src.baseline.build_pipeline", side_effect=record_pipeline), redirect_stdout(io.StringIO()):
                predictions, scores, counts, metrics = evaluate_oof(self.train, folds, deepcopy(self.config))
        np.testing.assert_array_equal(counts, np.ones(len(self.train), dtype=int))
        np.testing.assert_array_equal(predictions, np.asarray(self.labels)[scores.argmax(axis=1)])
        self.assertTrue(np.isfinite(scores).all())
        self.assertEqual(len(fitted_pipelines), 3)
        self.assertEqual(sum(item["validation_rows"] for item in metrics), len(self.train))
        for fold, pipeline in enumerate(fitted_pipelines):
            vectorizers = dict(pipeline.named_steps["features"].transformer_list)
            held_out_prompts = folds.loc[folds["fold"].eq(fold), "prompt_id"].unique()
            for prompt in held_out_prompts:
                marker = self.markers[prompt]
                # Each sentinel occurs in 3 held-out rows, so min_df would retain it if leaked.
                self.assertNotIn(marker, vectorizers["word"].vocabulary_)
                self.assertNotIn(marker[3:8], vectorizers["char"].vocabulary_)


if __name__ == "__main__":
    unittest.main()
