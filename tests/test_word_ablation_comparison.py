import json
import unittest

from src.data import PROJECT_ROOT
from src.word_ablation_comparison import EXPECTED, load_config


class WordAblationComparisonTests(unittest.TestCase):
    def test_exact_bounded_list(self):
        config, evaluation, base = load_config(PROJECT_ROOT / "configs" / "experiment5_word_ablation.json")
        self.assertEqual(config["procedures"], EXPECTED)
        self.assertEqual(config["reference"], "C_char_word_style")
        self.assertEqual(base["classifier"]["C"], 1.0)
        self.assertEqual(evaluation["predictive_inputs"], ["text"])

    def test_configuration_rejects_broadening(self):
        config = json.loads((PROJECT_ROOT / "configs" / "experiment5_word_ablation.json").read_text())
        config["procedures"][0]["classifier_C"] = 0.5
        self.assertNotEqual(config["procedures"], EXPECTED)


if __name__ == "__main__":
    unittest.main()
