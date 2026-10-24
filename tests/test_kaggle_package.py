"""Check the uploaded artifact itself, not project-only submission helpers."""

import ast
import io
import json
import os
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.data import PROJECT_ROOT, sha256
from src.style_features import StyleFeatures


class KagglePackageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = PROJECT_ROOT / "kaggle" / "name_that_llm.ipynb"
        cls.notebook = json.loads(cls.path.read_text(encoding="utf-8"))
        cls.temporary = tempfile.TemporaryDirectory()
        cls.namespace = {"__name__": "kaggle_package_test"}
        with patch.dict(os.environ, {"NAME_THAT_LLM_DATA_DIR": cls.temporary.name,
                                     "NAME_THAT_LLM_OUTPUT_DIR": cls.temporary.name}), redirect_stdout(io.StringIO()):
            for cell in cls.notebook["cells"]:
                if cell["cell_type"] != "code" or "train" in cell["metadata"]["tags"] or "predict" in cell["metadata"]["tags"]:
                    continue
                exec(compile(cell["source"], "<packaged-notebook>", "exec"), cls.namespace)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_clean_notebook_has_no_project_imports_installers_or_network_code(self):
        self.assertFalse(self.notebook["metadata"]["kaggle"]["isInternetEnabled"])
        forbidden = {"src", "requests", "urllib", "subprocess", "kagglehub", "huggingface_hub"}
        for cell in self.notebook["cells"]:
            if cell["cell_type"] != "code":
                continue
            self.assertIsNone(cell["execution_count"])
            self.assertEqual(cell["outputs"], [])
            self.assertNotIn("pip install", cell["source"])
            for node in ast.walk(ast.parse(cell["source"])):
                if isinstance(node, ast.ImportFrom):
                    self.assertEqual(node.level, 0)
                    self.assertNotIn((node.module or "").split(".")[0], forbidden)
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn(alias.name.split(".")[0], forbidden)
        manifest = json.loads((self.path.parent / "package_manifest.json").read_text())
        self.assertEqual(manifest["notebook_sha256"], sha256(self.path))
        self.assertEqual(manifest["default_data_dir"], "/kaggle/input/competitions/name-that-llm/")
        self.assertEqual(manifest["default_submission_path"], "/kaggle/working/submission.parquet")

    def test_embedded_style_values_and_selected_configuration_match_validated_model(self):
        texts = ["", "ASCII's and curly’s — capitals ABC 123.", "# Heading\n\nTwo sentences. Next one!", "a a a"]
        embedded = self.namespace["StyleFeatures"](include_raw_lengths=False).fit_transform(texts)
        reference = StyleFeatures(include_raw_lengths=False).fit_transform(texts)
        np.testing.assert_array_equal(embedded.toarray(), reference.toarray())
        selected = json.loads((PROJECT_ROOT / "artifacts" / "style_experiments" / "selected_model.json").read_text())
        for key, value in self.namespace["MODEL_CONFIG"].items():
            self.assertEqual(value, selected["base_model_config"][key])
        options = self.namespace["STYLE_OPTIONS"]
        self.assertFalse(options["include_raw_lengths"])
        self.assertEqual(options["style_weight"], selected["selected_pipeline_options"]["style_weight"])

    def test_submission_validation_rejects_malformed_outputs(self):
        labels = self.namespace["ALLOWED_LABELS"]
        test = pd.DataFrame({"id": ["00001", "NA", "null"], "text": ["a", "b", "c"]}, dtype="string")
        good = pd.DataFrame({"id": test["id"], "model": labels[:3]}, dtype="string")
        validate = self.namespace["validate_submission"]
        self.assertTrue(validate(good, test))
        malformed = [good[["model", "id"]], good.iloc[:2], good.iloc[::-1].reset_index(drop=True)]
        duplicate = good.copy()
        duplicate.loc[1, "id"] = duplicate.loc[0, "id"]
        malformed.append(duplicate)
        numeric = good.copy()
        numeric["id"] = [1, 2, 3]
        malformed.append(numeric)
        missing = good.copy()
        missing.loc[0, "model"] = pd.NA
        malformed.append(missing)
        unknown = good.copy()
        unknown.loc[0, "model"] = "not-an-allowed-label"
        malformed.append(unknown)
        changed = good.copy()
        changed.loc[0, "id"] = "1"
        malformed.append(changed)
        for output in malformed:
            with self.subTest(output=output.to_dict()), self.assertRaises(ValueError):
                validate(output, test)

    def test_csv_literal_ids_and_batched_parquet_roundtrip(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            ids = ["00001", "NA", "null", "with space", "é-id"]
            original = pd.DataFrame({"id": ids, "text": ["", "x", "y", "z", "text"]})
            original.to_csv(root / "test.csv", index=False)
            test = self.namespace["read_string_csv"](root / "test.csv")
            self.assertEqual(test["id"].tolist(), ids)
            label = self.namespace["ALLOWED_LABELS"][0]
            fake_model = SimpleNamespace(predict=lambda text: np.repeat(label, len(text)))
            result = self.namespace["predict_submission"](fake_model, test, root / "submission.parquet", batch_size=2)
            self.assertEqual(result["id"].tolist(), ids)
            self.assertEqual(result.columns.tolist(), ["id", "model"])
            self.assertEqual(len(result), 5)
            self.assertFalse(result.isna().any().any())


if __name__ == "__main__":
    unittest.main()
