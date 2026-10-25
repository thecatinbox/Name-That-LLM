import ast
import io
import json
import os
from contextlib import redirect_stdout
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src.data import PROJECT_ROOT, sha256
from src.style_features import StyleFeatures


class FullStylePackageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = PROJECT_ROOT / "kaggle" / "name_that_llm_full_style.ipynb"
        cls.notebook = json.loads(cls.path.read_text(encoding="utf-8")); cls.temporary = tempfile.TemporaryDirectory()
        cls.namespace = {"__name__": "full_style_package_test"}
        with patch.dict(os.environ, {"NAME_THAT_LLM_DATA_DIR": cls.temporary.name,
                                     "NAME_THAT_LLM_OUTPUT_DIR": cls.temporary.name}), redirect_stdout(io.StringIO()):
            for cell in cls.notebook["cells"]:
                if cell["cell_type"] != "code" or "train" in cell["metadata"]["tags"] or "predict" in cell["metadata"]["tags"]: continue
                exec(compile(cell["source"], "<full-style-notebook>", "exec"), cls.namespace)

    @classmethod
    def tearDownClass(cls): cls.temporary.cleanup()

    def test_separate_notebook_is_offline_self_contained_and_manifest_aligned(self):
        self.assertFalse(self.notebook["metadata"]["kaggle"]["isInternetEnabled"])
        forbidden = {"src", "requests", "urllib", "subprocess", "kagglehub", "huggingface_hub"}
        for cell in self.notebook["cells"]:
            if cell["cell_type"] != "code": continue
            self.assertIsNone(cell["execution_count"]); self.assertEqual(cell["outputs"], [])
            for node in ast.walk(ast.parse(cell["source"])):
                if isinstance(node, ast.ImportFrom): self.assertEqual(node.level, 0); self.assertNotIn((node.module or "").split(".")[0], forbidden)
                if isinstance(node, ast.Import):
                    for alias in node.names: self.assertNotIn(alias.name.split(".")[0], forbidden)
        manifest = json.loads((self.path.parent / "package_manifest_full_style.json").read_text())
        self.assertEqual(manifest["notebook_sha256"], sha256(self.path))
        self.assertEqual(manifest["selected_variant"], "tfidf_style_full_w1")
        self.assertFalse(manifest["automatic_champion_replacement"])

    def test_embedded_full_style_values_and_options(self):
        texts = ["", "One sentence.", "A\n\nB!", "123 — XYZ"]
        embedded = self.namespace["StyleFeatures"](include_raw_lengths=True).fit_transform(texts)
        reference = StyleFeatures(include_raw_lengths=True).fit_transform(texts)
        np.testing.assert_array_equal(embedded.toarray(), reference.toarray())
        self.assertEqual(embedded.shape[1], 33)
        self.assertEqual(self.namespace["STYLE_OPTIONS"], {"include_tfidf": True, "include_raw_lengths": True, "style_weight": 1.0})


if __name__ == "__main__": unittest.main()
