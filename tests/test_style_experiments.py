"""Cached sparse block equivalence and conservative experiment selection checks."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from sklearn.base import clone

from src.baseline import build_pipeline
from src.data import PROJECT_ROOT
from src.folds import load_or_create_folds
from src.style_features import build_style_pipeline, make_style_block
from src.style_experiments import combine_blocks, paired_prompt_bootstrap, retention_reasons
from src.selected_model import load_selected_pipeline
from src.style_tuning import variants
from src.nested_setfit import _grouped_splits, _parameter_grid, _select_by_inner_score


class StyleExperimentTests(unittest.TestCase):
    def test_tuning_grid_has_one_current_best_reference(self):
        choices = variants([0.5, 1.0, 1.5], [0.25, 0.5, 1.0, 2.0, 4.0])
        self.assertEqual(len(choices), 15)
        self.assertEqual(sum(choice["reference"] for choice in choices), 1)
        reference = next(choice for choice in choices if choice["reference"])
        self.assertEqual((reference["style_weight"], reference["C"]), (1.0, 1.0))
        with self.assertRaisesRegex(ValueError, "exactly one"):
            variants([0.5], [0.5])

    def test_nested_split_keeps_prompts_whole_and_all_labels(self):
        labels = ["a", "b", "c"]
        train = pd.DataFrame([
            {"id": f"{prompt}-{label}", "prompt_id": f"p{prompt}", "model": label, "text": "passage"}
            for prompt in range(12) for label in labels
        ], dtype="string")
        splits = _grouped_splits(train, np.arange(len(train)), 3, 42, labels)
        self.assertEqual(len(splits), 3)
        for fit, valid in splits:
            self.assertFalse(set(train["prompt_id"].iloc[fit]) & set(train["prompt_id"].iloc[valid]))
            self.assertEqual(set(train["model"].iloc[fit]), set(labels))
            self.assertEqual(set(train["model"].iloc[valid]), set(labels))

    def test_nested_grid_and_inner_selection_are_deterministic(self):
        config = json.loads((PROJECT_ROOT / "configs" / "nested_setfit.json").read_text())
        self.assertEqual(len(_parameter_grid(config)), 9)
        self.assertEqual(_select_by_inner_score([
            {"mean_inner_balanced_accuracy": 0.3},
            {"mean_inner_balanced_accuracy": 0.4},
            {"mean_inner_balanced_accuracy": 0.4},
        ], "mean_inner_balanced_accuracy"), 1)

    def test_selection_loader_defaults_to_tfidf_if_style_was_rejected(self):
        base = json.loads((PROJECT_ROOT / "configs" / "baseline.json").read_text())
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            selection = {"base_model_config": base, "selected_variant": "tfidf", "retain_style": False,
                         "selected_pipeline_options": {"style": False}}
            path = directory / "selected_model.json"
            path.write_text(json.dumps(selection), encoding="utf-8")
            status = {"status": "completed", "selected_variant": "tfidf"}
            (directory / "run_status.json").write_text(json.dumps(status), encoding="utf-8")
            pipeline = load_selected_pipeline(path)
            self.assertEqual([name for name, _ in pipeline.named_steps["features"].transformer_list], ["char", "word"])
            status["status"] = "failed"
            (directory / "run_status.json").write_text(json.dumps(status), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "completed"):
                load_selected_pipeline(path)

    def test_cached_sparse_blocks_match_optional_sklearn_pipeline(self):
        config = json.loads((PROJECT_ROOT / "configs" / "baseline.json").read_text())
        config["features"]["char"]["min_df"] = 1
        config["features"]["word"]["min_df"] = 1
        texts = pd.Series(["One red sample!", "Another blue sample.", "A green SAMPLE; yes."] * 2)
        labels = ["a", "b", "c"] * 2
        pipeline = build_style_pipeline(config, style_weight=0.5, include_raw_lengths=False)
        pipeline.fit(texts, labels)
        expected = pipeline.named_steps["features"].transform(texts)
        text = clone(build_pipeline(config).named_steps["features"]).fit_transform(texts, labels)
        style = make_style_block(False).fit_transform(texts, labels)
        actual = combine_blocks(text, style, {"tfidf": True, "style": True, "style_weight": 0.5})
        self.assertEqual(actual.shape, expected.shape)
        np.testing.assert_allclose((actual - expected).data, 0, atol=1e-15)

    def test_whole_prompt_bootstrap_is_paired_and_keeps_all_classes(self):
        labels = ["a", "b", "c"]
        train = pd.DataFrame([
            {"id": f"{prompt}-{label}", "prompt_id": f"p{prompt}", "model": label, "text": "passage"}
            for prompt in range(6) for label in labels
        ], dtype="string")
        with tempfile.TemporaryDirectory() as temporary:
            folds, _, _ = load_or_create_folds(train, Path(temporary) / "folds.csv", labels)
        reference = np.asarray(["a"] * len(train))
        results = paired_prompt_bootstrap(train, folds, {
            "tfidf": reference, "identical": reference.copy(), "perfect": train["model"].to_numpy(),
        }, labels, {"resamples": 500, "random_state": 42, "confidence": 0.95})
        np.testing.assert_array_equal(results["identical"]["simultaneous_ci95_pp"], [0, 0])
        np.testing.assert_allclose(results["perfect"]["simultaneous_ci95_pp"], [200 / 3, 200 / 3])

    def test_retention_rejects_length_shortcut_or_uncertain_gain(self):
        rule = json.loads((PROJECT_ROOT / "configs" / "style_experiments.json").read_text())["retention_rule"]
        baseline = {"pooled_balanced_accuracy": 0.30, "folds": [{"balanced_accuracy": 0.30}] * 3}
        candidate = {"pooled_balanced_accuracy": 0.31,
                     "folds": [{"balanced_accuracy": 0.31, "warnings": []}] * 3}
        interval = {"simultaneous_ci95_pp": [0.1, 2.0]}
        self.assertEqual(retention_reasons({"include_raw_lengths": False}, candidate, interval, baseline, rule), [])
        self.assertTrue(retention_reasons({"include_raw_lengths": True}, candidate, interval, baseline, rule))
        self.assertTrue(retention_reasons({"include_raw_lengths": False}, candidate,
                                        {"simultaneous_ci95_pp": [-0.1, 2.0]}, baseline, rule))
        warned = deepcopy(candidate)
        warned["folds"][0]["warnings"] = ["solver failed to converge"]
        self.assertTrue(retention_reasons({"include_raw_lengths": False}, warned, interval, baseline, rule))


if __name__ == "__main__":
    unittest.main()
