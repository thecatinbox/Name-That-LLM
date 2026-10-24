import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.nested_evaluation import (
    canonical_json_hash,
    load_protocol,
    make_group_splits,
    paired_prompt_bootstrap,
)


ROOT = Path(__file__).resolve().parents[1]


class NestedEvaluationTests(unittest.TestCase):
    def synthetic(self):
        rows = []
        for prompt in range(9):
            for label in ("a", "b", "c"):
                rows.append({"id": f"{prompt}-{label}", "prompt_id": f"p{prompt}",
                             "text": f"text {prompt} {label}", "model": label})
        return pd.DataFrame(rows)

    def test_group_splits_are_deterministic_complete_and_prompt_disjoint(self):
        train = self.synthetic()
        indices = np.arange(len(train))
        first = make_group_splits(train, indices, 3, 42, ["a", "b", "c"])
        second = make_group_splits(train, indices, 3, 42, ["a", "b", "c"])
        held_out = []
        for (fit_a, valid_a), (fit_b, valid_b) in zip(first, second):
            np.testing.assert_array_equal(fit_a, fit_b)
            np.testing.assert_array_equal(valid_a, valid_b)
            self.assertFalse(set(train.iloc[fit_a].prompt_id) & set(train.iloc[valid_a].prompt_id))
            held_out.extend(valid_a.tolist())
        self.assertEqual(sorted(held_out), indices.tolist())

    def test_bootstrap_samples_prompts_and_averages_repeats(self):
        train = self.synthetic()
        truth = train.model.to_numpy()
        reference = np.stack([truth.copy(), truth.copy()])
        candidate = reference.copy()
        candidate[:, train.prompt_id.eq("p0").to_numpy()] = "b"
        result = paired_prompt_bootstrap(train, {"reference": reference, "candidate": candidate},
                                         "reference", ["a", "b", "c"], 500, 0.95, 7)
        self.assertEqual(result["candidate"]["resampling_unit"], "prompt_id")
        self.assertEqual(result["candidate"]["repeats_averaged_within_draw"], 2)
        self.assertLess(result["candidate"]["mean_gain_pp"], 0)

    def test_protocol_is_bounded_and_champion_fixed(self):
        config, base = load_protocol()
        self.assertEqual([item["name"] for item in config["procedures"]],
                         ["fixed_champion", "char_style_no_word"])
        self.assertTrue(all(not item["tunable"] for item in config["procedures"]))
        self.assertEqual(config["outer"]["repeat_seeds"], [42, 1729, 31415])
        self.assertEqual(base["predictive_inputs"], ["text"])
        self.assertEqual(len(canonical_json_hash(config)), 64)

    def test_changed_candidate_list_is_rejected(self):
        config = json.loads((ROOT / "configs" / "experiment5_evaluation.json").read_text())
        config["procedures"].append({"name": "posthoc"})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "procedure list changed"):
                load_protocol(path)


if __name__ == "__main__":
    unittest.main()
