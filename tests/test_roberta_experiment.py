import unittest

from src.data import PROJECT_ROOT
from src.roberta_experiment import load_config


class RobertaExperimentTests(unittest.TestCase):
    def test_bounded_protocol(self):
        config = load_config(PROJECT_ROOT / "configs" / "experiment5_roberta.json")
        self.assertEqual(config["training"]["learning_rates"], [1e-5, 2e-5])
        self.assertEqual(config["training"]["max_epochs"], 10)
        self.assertEqual(config["training"]["effective_batch_size"], 16)
        self.assertEqual(config["model"]["max_length"], 512)
        self.assertEqual(config["predictive_inputs"], ["text"])
        self.assertTrue(config["hardware_gate"]["full_run_requires_cuda"])

    def test_checkpoint_is_immutable_and_head_has_18_labels(self):
        config = load_config(PROJECT_ROOT / "configs" / "experiment5_roberta.json")
        self.assertEqual(len(config["model"]["revision"]), 40)
        self.assertEqual(config["model"]["num_labels"], 18)
        self.assertEqual(config["model"]["license"], "MIT")


if __name__ == "__main__": unittest.main()
