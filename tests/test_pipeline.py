"""Meaningful integrity and validation checks; run with unittest discovery."""

from pathlib import Path
from io import BytesIO
import json
import tempfile
import unittest
from unittest.mock import patch
import warnings
from zipfile import ZipFile

import pandas as pd

from src.data import EXPECTED_FILES, extract_archive, prediction_text, sha256, training_inputs
from src.validation import make_grouped_folds, score_predictions


class ArchiveTests(unittest.TestCase):
    def make_archive(self, root: Path, names=None) -> Path:
        path = root / "input.zip"
        with ZipFile(path, "w") as archive:
            for name in (sorted(EXPECTED_FILES) if names is None else names):
                archive.writestr(name, (name + " original bytes").encode())
        return path

    def test_extract_and_rerun_preserve_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = self.make_archive(root)
            digest = sha256(archive)
            raw = root / "raw"
            first = extract_archive(archive, raw)
            before = {path.name: (path.read_bytes(), path.stat().st_mtime_ns) for path in raw.iterdir()}
            second = extract_archive(archive, raw)
            self.assertEqual(first, second)
            self.assertEqual(sha256(archive), digest)
            self.assertEqual(before, {path.name: (path.read_bytes(), path.stat().st_mtime_ns) for path in raw.iterdir()})

    def test_conflicting_raw_data_is_not_overwritten_or_partially_extracted(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = self.make_archive(root)
            raw = root / "raw"
            raw.mkdir()
            conflict = raw / "train.csv"
            conflict.write_bytes(b"keep this user data")
            with self.assertRaisesRegex(ValueError, "differs"):
                extract_archive(archive, raw)
            self.assertEqual(conflict.read_bytes(), b"keep this user data")
            self.assertEqual([path.name for path in raw.iterdir()], ["train.csv"])

    def test_rejects_traversal_nested_missing_and_duplicate_entries(self):
        cases = [
            ["../train.csv", "test.csv", "sample_submission.parquet"],
            ["nested/train.csv", "test.csv", "sample_submission.parquet"],
            ["train.csv", "test.csv"],
            ["train.csv", "train.csv", "test.csv", "sample_submission.parquet"],
        ]
        for names in cases:
            with self.subTest(names=names), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    archive = self.make_archive(root, names)
                with self.assertRaisesRegex(ValueError, "Unexpected ZIP"):
                    extract_archive(archive, root / "raw")
                self.assertFalse((root / "raw").exists())


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.train = pd.DataFrame([
            {"id": f"id-{prompt}-{label}", "prompt_id": f"p-{prompt}", "text": f"Passage {prompt} {label}", "model": label}
            for prompt in range(6) for label in ("a", "b", "c")
        ], dtype="string")

    def test_features_are_only_text(self):
        inputs = training_inputs(self.train)
        self.assertIsInstance(inputs.X, pd.Series)
        pd.testing.assert_series_equal(inputs.X, self.train["text"])
        pd.testing.assert_series_equal(inputs.groups, self.train["prompt_id"])
        test = self.train[["id", "text"]]
        pd.testing.assert_series_equal(prediction_text(test), test["text"])

    def test_whole_prompts_are_held_out_once_with_all_labels(self):
        config = {"strategy": "StratifiedGroupKFold", "n_splits": 3, "shuffle": True, "random_state": 42}
        folds, summaries = make_grouped_folds(self.train, config)
        self.assertEqual(set(folds["id"]), set(self.train["id"]))
        self.assertEqual(folds.groupby("prompt_id")["fold"].nunique().max(), 1)
        self.assertEqual(set(folds["fold"]), {0, 1, 2})
        for fold in range(3):
            held_out = folds["fold"].eq(fold)
            self.assertFalse(set(folds.loc[held_out, "prompt_id"]) & set(folds.loc[~held_out, "prompt_id"]))
            self.assertEqual(set(folds.loc[held_out, "model"]), {"a", "b", "c"})
        self.assertTrue(all(summary["overlapping_prompts"] == 0 for summary in summaries))

    def test_balanced_accuracy_gives_equal_weight_to_labels(self):
        self.assertEqual(score_predictions(["a", "a", "a", "b"], ["a", "a", "a", "a"]), 0.5)

    def test_failed_audit_removes_stale_validation_folds(self):
        from src.audit import run_audit
        from src.data import PROJECT_ROOT

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = json.loads((PROJECT_ROOT / "configs" / "audit.json").read_text(encoding="utf-8"))
            config["validation"]["n_splits"] = 3
            config["previous_observations_to_verify"] = {
                "training_rows": 18, "labels": 3, "prompt_ids": 6,
                "default_rows_per_label": 6, "rows_per_label_exceptions": {}, "visible_test_rows": 3,
            }
            config_path = root / "audit.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            test = pd.DataFrame({"id": ["t1", "t2", "t3"], "text": ["first test passage", "second test passage", "third test passage"]})
            # Same shape but wrong IDs: audit must fail and invalidate older splits.
            sample = pd.DataFrame({"id": ["wrong1", "wrong2", "wrong3"], "model": ["a", "a", "a"]})
            parquet = BytesIO()
            sample.to_parquet(parquet, engine="pyarrow", index=False)
            with ZipFile(root / "name-that-llm.zip", "w") as archive:
                archive.writestr("train.csv", self.train.to_csv(index=False))
                archive.writestr("test.csv", test.to_csv(index=False))
                archive.writestr("sample_submission.parquet", parquet.getvalue())
            artifact_dir = root / "artifacts"
            artifact_dir.mkdir()
            stale = artifact_dir / "validation_folds.csv"
            stale.write_text("old split metadata", encoding="utf-8")
            with patch("src.audit.PROJECT_ROOT", root):
                result = run_audit(config_path)
            self.assertEqual(result["status"], "error")
            self.assertEqual(result["validation"]["folds"], [])
            self.assertFalse(stale.exists())
            self.assertIn("3 StratifiedGroupKFold splits", (root / "reports" / "data_audit.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
