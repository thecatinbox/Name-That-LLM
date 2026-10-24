"""Feature-block composition and repeated grouped-validation safeguards."""

import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
from sklearn.base import clone

from src.baseline import build_pipeline
from src.data import PROJECT_ROOT
from src.feature_ablation import (
    _combine,
    _fit_blocks,
    _prompt_splits,
    _select_candidate,
    _validate_candidates,
)
from src.style_features import build_style_pipeline


class FeatureAblationTests(unittest.TestCase):
    def test_config_has_five_nonduplicated_feature_families(self):
        config = json.loads((PROJECT_ROOT / "configs" / "feature_ablation.json").read_text())
        candidates = _validate_candidates(config)
        self.assertEqual(
            {candidate["name"] for candidate in candidates},
            {"char_tfidf", "word_tfidf", "char_word_tfidf", "style_only", "char_word_style"},
        )

    def test_grouped_splits_hold_prompts_whole_and_keep_all_labels(self):
        labels = ["alpha", "bravo", "charlie"]
        train = pd.DataFrame([
            {"id": f"{prompt}-{label}", "prompt_id": f"p{prompt}", "model": label, "text": "passage"}
            for prompt in range(12) for label in labels
        ], dtype="string")
        splits = _prompt_splits(train, np.arange(len(train)), 3, 42, labels)
        self.assertEqual(len(splits), 3)
        for fit, valid in splits:
            self.assertFalse(set(train["prompt_id"].iloc[fit]) & set(train["prompt_id"].iloc[valid]))
            self.assertEqual(set(train["model"].iloc[fit]), set(labels))
            self.assertEqual(set(train["model"].iloc[valid]), set(labels))

    def test_feature_blocks_reproduce_existing_tfidf_and_style_compositions(self):
        config = json.loads((PROJECT_ROOT / "configs" / "baseline.json").read_text())
        config["features"]["char"]["min_df"] = 1
        config["features"]["word"]["min_df"] = 1
        texts = pd.Series([
            "A red sample, with punctuation!", "Blue words in this sample.",
            "Green writing differs; yes.", "Another red sample with lines\nsecond line.",
            "Blue sample: longer words appear.", "Green text includes (parentheses).",
        ])
        labels = pd.Series(["alpha", "bravo", "charlie"] * 2)
        fit_blocks, valid_blocks = _fit_blocks(config, texts, labels, texts)
        variants = [
            {"name": "char_word_tfidf", "blocks": ["char", "word"]},
            {"name": "char_word_style", "blocks": ["char", "word", "style"]},
        ]

        reference = clone(build_pipeline(config).named_steps["features"])
        expected_tfidf = reference.fit_transform(texts, labels).tocsr()
        np.testing.assert_allclose(
            (_combine(fit_blocks, variants[0], 1.0) - expected_tfidf).data, 0, atol=1e-14,
        )

        style_pipeline = build_style_pipeline(
            config, include_tfidf=True, include_raw_lengths=False, style_weight=1.0,
        )
        expected_combined = style_pipeline.named_steps["features"].fit_transform(texts, labels).tocsr()
        actual_combined = _combine(fit_blocks, variants[1], 1.0)
        np.testing.assert_allclose((actual_combined - expected_combined).data, 0, atol=1e-14)
        self.assertEqual(_combine(valid_blocks, variants[1], 1.0).shape, expected_combined.shape)

    def test_inner_selection_breaks_ties_deterministically(self):
        chosen = _select_candidate([
            {"candidate": "word_tfidf", "C": 1.0, "mean_inner_balanced_accuracy": 0.4},
            {"candidate": "char_tfidf", "C": 2.0, "mean_inner_balanced_accuracy": 0.4},
            {"candidate": "char_tfidf", "C": 1.0, "mean_inner_balanced_accuracy": 0.4},
        ], ["char_tfidf", "word_tfidf"])
        self.assertEqual(chosen["candidate"], "char_tfidf")
        self.assertEqual(chosen["C"], 1.0)


if __name__ == "__main__":
    unittest.main()
