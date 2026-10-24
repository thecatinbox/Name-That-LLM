"""Safety, layout normalization, raw-length ablation and fold-local scaling."""

import unittest

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from src.style_features import RAW_LENGTH_NAMES, INVERSE_LENGTH_NAMES, StyleFeatures, build_style_pipeline, make_style_block
from src.data import PROJECT_ROOT
import json


class StyleFeatureTests(unittest.TestCase):
    def test_empty_missing_and_punctuation_only_are_finite_sparse(self):
        transform = StyleFeatures().fit([""])
        values = transform.transform(["", "   ", None, np.nan, "!!!", "😀"])
        self.assertTrue(sparse.isspmatrix_csr(values))
        self.assertTrue(np.isfinite(values.data).all())
        self.assertEqual(values[0].nnz, 0)
        self.assertEqual(values[2].nnz, 0)
        self.assertEqual(values.shape[1], len(transform.get_feature_names_out()))

    def test_counts_segmentation_and_ratios_have_defined_denominators(self):
        text = "AA aa. B!\n\n# Title\n- 12, x; (Y):"
        transform = StyleFeatures().fit([text])
        features = dict(zip(transform.get_feature_names_out(), transform.transform([text]).toarray()[0]))
        self.assertAlmostEqual(np.expm1(features["log1p_character_count"]), len(text))
        self.assertAlmostEqual(np.expm1(features["log1p_paragraph_count"]), 2)
        self.assertAlmostEqual(np.expm1(features["log1p_newline_count"]), 3)
        self.assertAlmostEqual(np.expm1(features["log1p_sentence_count"]), 4)
        self.assertAlmostEqual(features["sentence_words_mean"], 1.75)
        self.assertAlmostEqual(features["comma_rate"], 1 / len(text))
        self.assertAlmostEqual(features["parenthesis_rate"], 2 / len(text))
        self.assertAlmostEqual(features["digit_character_ratio"], 2 / len(text))
        self.assertAlmostEqual(features["markdown_heading_line_ratio"], 1 / 3)
        self.assertAlmostEqual(features["markdown_list_line_ratio"], 1 / 3)
        self.assertLess(features["type_token_ratio"], 1)

    def test_clone_get_names_and_conservative_length_ablation(self):
        transform = clone(StyleFeatures(include_raw_lengths=False))
        with self.assertRaises(NotFittedError):
            transform.transform(["text"])
        transform.fit(pd.Series(["One sentence."]))
        self.assertFalse(set(RAW_LENGTH_NAMES) & set(transform.get_feature_names_out()))
        self.assertFalse(set(INVERSE_LENGTH_NAMES) & set(transform.get_feature_names_out()))
        self.assertIn("type_token_ratio", transform.get_feature_names_out())
        self.assertEqual(transform.transform([]).shape, (0, len(transform.get_feature_names_out())))

    def test_scaler_uses_training_maxima_and_never_refits_on_validation(self):
        block = make_style_block()
        train = block.fit_transform(["a", "a b"])
        saved = block.named_steps["scale"].max_abs_.copy()
        valid = block.transform(["a " * 100])
        np.testing.assert_array_equal(block.named_steps["scale"].max_abs_, saved)
        index = list(block.get_feature_names_out()).index("log1p_word_count")
        self.assertGreater(valid[0, index], 1)
        self.assertTrue(sparse.issparse(train) and sparse.issparse(valid))

    def test_rejects_id_group_tables_and_single_string(self):
        for bad in ("one passage", pd.DataFrame({"text": ["x"], "id": ["1"]})):
            with self.assertRaises(ValueError):
                StyleFeatures().fit(bad)

    def test_optional_union_keeps_tfidf_sparse(self):
        config = json.loads((PROJECT_ROOT / "configs" / "baseline.json").read_text())
        config["features"]["char"]["min_df"] = 1
        config["features"]["word"]["min_df"] = 1
        pipeline = build_style_pipeline(config, style_weight=0.1)
        texts = pd.Series(["alpha words here", "beta words here", "gamma words here"] * 2)
        pipeline.fit(texts, ["a", "b", "c"] * 2)
        transformed = pipeline.named_steps["features"].transform(texts)
        self.assertTrue(sparse.issparse(transformed))
        self.assertEqual(pipeline.named_steps["features"].transformer_weights["style"], 0.1)


if __name__ == "__main__":
    unittest.main()
