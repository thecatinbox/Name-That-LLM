import json
from pathlib import Path
import unittest

import numpy as np
from scipy import sparse
from sklearn.base import clone

from src.enhanced_style_features import EnhancedStyleFeatures, make_enhanced_style_block


ROOT = Path(__file__).resolve().parents[1]


class EnhancedStyleTests(unittest.TestCase):
    def test_empty_unicode_and_short_text_are_finite_sparse(self):
        values = ["", "?", "I can't! “Yes?”\n• item", None]
        transformer = EnhancedStyleFeatures(include_raw_lengths=True).fit(values)
        matrix = transformer.transform(values)
        self.assertTrue(sparse.isspmatrix_csr(matrix))
        self.assertEqual(matrix.shape, (4, 45))
        self.assertTrue(np.isfinite(matrix.data).all())

    def test_length_ablation_removes_old_and_new_raw_lengths(self):
        full = EnhancedStyleFeatures(True).fit(["One sentence."])
        ablated = EnhancedStyleFeatures(False).fit(["One sentence."])
        full_names = set(full.get_feature_names_out())
        ablated_names = set(ablated.get_feature_names_out())
        self.assertIn("sentence_words_max", full_names)
        self.assertNotIn("sentence_words_max", ablated_names)
        self.assertNotIn("log1p_character_count", ablated_names)
        self.assertEqual(len(ablated_names), 34)

    def test_scaling_is_fold_local_and_cloneable(self):
        block = clone(make_enhanced_style_block(False))
        train = ["Short text.", "This is a somewhat longer training passage!"]
        valid = ["? " * 100]
        block.fit(train)
        before = block.named_steps["scale"].scale_.copy()
        transformed = block.transform(valid)
        self.assertTrue(sparse.issparse(transformed))
        np.testing.assert_array_equal(before, block.named_steps["scale"].scale_)

    def test_saved_selection_preserves_existing_notebook(self):
        selection = json.loads((ROOT / "artifacts" / "feature_upgrade" / "selection.json").read_text())
        self.assertEqual(selection["selected_model"], "unchanged_current_best")
        self.assertFalse(selection["notebook_updated"])


if __name__ == "__main__":
    unittest.main()
