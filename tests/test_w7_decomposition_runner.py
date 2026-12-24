"""CPU orchestration test with synthetic data. Run with the repository dependencies installed."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "project_code" / "src"))
from experiments.rope import w7_dense_decomposition as runner


class RunnerSmoke(unittest.TestCase):
    def test_safe_batches(self):
        for n in range(2, 40):
            for requested in range(1, 20):
                size = runner._safe_batch(n, requested)
                self.assertGreaterEqual(size, 2)
                self.assertNotEqual(n % size, 1)

    def test_synthetic_run(self):
        data = SimpleNamespace(rows=lambda *args, **kwargs: np.arange(8))
        backbone = SimpleNamespace(model=torch.nn.Linear(4, 4), device=torch.device("cpu"), source="timm",
                                   n_prefix=1, blocks=[None, None, object()])
        backbone.model.blocks = torch.nn.ModuleList([torch.nn.Identity() for _ in range(3)])
        sae = SimpleNamespace(d_hidden=20)
        stats = (torch.ones(20), torch.ones(20), torch.ones(20))
        head = SimpleNamespace(digest=lambda: "fake")
        def score(*args):
            # Both factories must construct valid context managers.
            for factory in args[4:6]:
                self.assertTrue(hasattr(factory(backbone.model), "__enter__"))
            outputs = {"segmentation": {"rows": np.arange(8), "confusion": np.ones((8, 4))}}
            return {"segmentation": {"miou": (50., 1.)}}, outputs
        with tempfile.TemporaryDirectory() as folder, \
             patch.object(runner.dense, "_load_data", return_value=data), \
             patch.object(runner.dense.dense_backbones, "load_backbone", return_value=backbone), \
             patch.object(runner.dense, "_head", return_value=(head, 224, Path("head.npz"))), \
             patch.object(runner.dense, "_balanced_placement_batch", return_value=8), \
             patch.object(runner.w7, "load_sae_and_features", return_value=(sae, [1], "sae.pt", "sel.json")), \
             patch.object(runner.w7, "load_top_features", return_value=[1, 2]), \
             patch.object(runner.dense, "_dense_latent_stats", return_value=(stats, list(range(8)))), \
             patch.object(runner, "_estimate_means", return_value=((torch.zeros(1, 4), torch.zeros(3, 4)), list(range(8)))), \
             patch.object(runner.dense, "_score_condition", side_effect=score), \
             patch.object(runner.dense, "_paired", return_value={"miou": (0., 0.)}):
            result = runner.run_model("supervised", sae_configs=[(64, 5)], pilot=True,
                                      pilot_images=8, output_dir=folder,
                                      conditions=["embed_mean", "pos_zero", "pos_zero_err",
                                                  "patch_none", "patch_global", "patch_image",
                                                  "patch_other_image", "patch_position",
                                                  "patch_position_perm", "patch_image_position"])
            saved = json.loads(Path(result["result_file"]).read_text())
            self.assertEqual((saved["model"], saved["dataset"], saved["axis"]), ("supervised", "pets", "both"))
            self.assertIn("patch_position__top64_5x_minus_patch_position_perm__top64_5x",
                          saved["primary_pairwise_controls"])
            self.assertIn("pos_zero_err__top64_5x_minus_patch_image_position__top64_5x",
                          saved["primary_pairwise_controls"])
            self.assertTrue(all(Path(p).is_file() for p in saved["output_arrays"].values()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
