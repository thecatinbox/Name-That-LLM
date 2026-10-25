import unittest

from src.data import PROJECT_ROOT
from src.roberta_experiment import load_config
from src.roberta_gpu_runner import indices_for_outer, protocol_identity
import pandas as pd


class RobertaGpuRunnerTests(unittest.TestCase):
    def test_protocol_identity_and_first_outer(self):
        config_path = PROJECT_ROOT / "configs/experiment5_roberta.json"; config = load_config(config_path)
        identity = protocol_identity(config_path, config)
        self.assertEqual(identity["model_revision"], config["model"]["revision"])
        outer = pd.read_parquet(PROJECT_ROOT / config["evaluation_artifacts"] / "outer_fold_assignments.parquet")
        fit, valid = indices_for_outer(outer, 0, 0, 2699)
        self.assertEqual((len(fit), len(valid)), (1799, 900))
        self.assertFalse(set(fit) & set(valid))


if __name__ == "__main__": unittest.main()
