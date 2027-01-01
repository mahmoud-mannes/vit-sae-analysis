"""Offline W7 spatial probe smoke tests. No downloads or checkpoints needed."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "project_code" / "src"))
from experiments.rope import w7_spatial_probe_core as spatial
from experiments.rope import w7_spatial_probe_runner as runner
from experiments.rope import w7_spatial_necessity as necessity
from experiments.rope import w7_spatial_sufficiency as sufficiency
from dense_prediction.backbones import Backbone
from SAE.sae import SAE


class SpatialSmoke(unittest.TestCase):
    def test_mapping_and_statistics(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "sel.json"
            p.write_text(json.dumps({"APE_layer_2": {"(0, 0)": [1, 3], "(1, 1)": [2, 4]}}))
            pairs = spatial.feature_ids(p)
            row, col = spatial.assign(pairs, torch.tensor([[0., 2., 0., 0., 0.], [0., 0., 3., 0., 0.]]),
                                       torch.tensor([[0., 0., 0., 4., 0.], [0., 0., 0., 0., 5.]]))
            self.assertEqual([x["preferred"] for x in row], [0, 1])
            self.assertEqual([x["preferred"] for x in col], [0, 1])
            effect = np.array([.8, .2, .3, .1])
            self.assertAlmostEqual(spatial.specificity(effect, 0, 0)["intersection_beyond_axes"], .4)
            np.testing.assert_allclose(spatial.accuracy_map(np.eye(4)), np.ones(4))

    def test_full_pipelines(self):
        from transformers import ViTConfig, ViTForImageClassification
        torch.manual_seed(1)
        model = ViTForImageClassification(ViTConfig(image_size=224, patch_size=16, hidden_size=32,
            num_hidden_layers=3, num_attention_heads=4, intermediate_size=64)).eval()
        backbone = Backbone("supervised", model, "transformers", "ape", (), ())
        sae = SAE(32, 80, architecture="topk", k=4).eval()
        rng = np.random.default_rng(1)
        with tempfile.TemporaryDirectory() as folder:
            sel = Path(folder) / "sel.json"
            sel.write_text(json.dumps({"APE_layer_2": {"(0, 0)": [1, 3], "(1, 1)": [2, 4]}}))
            def cache(_ds, _proc, _source, n, *_args):
                return rng.normal(size=(n, 3, 224, 224)).astype("float32"), np.arange(n)
            with patch.object(runner.imagenet, "_check_files"), \
                 patch.object(runner.imagenet, "load_backbone", return_value=(backbone, None)), \
                 patch.object(runner.w7, "imagenet_dataset", return_value=None), \
                 patch.object(runner.w7, "load_sae_and_features", return_value=(sae, [], "sae.pt", sel)), \
                 patch.object(runner.reads, "cache_images", side_effect=cache):
                for api in (necessity, sufficiency):
                    result = api.run_model("supervised", pilot=True, pilot_images=5, number_images=1000,
                        calibration_images=2, probe_passes=1, probe_batch_size=256, batch_size=2,
                        output_dir=folder, cache_dir=folder, device="cpu")
                    self.assertEqual(result["protocol"]["number_images"], 5)
                    self.assertEqual(len(result["pairs"]), 4)
                    self.assertEqual(len(result["singles"]), 4)
                    self.assertTrue(Path(result["result_file"]).is_file())
                    for rec in result["conditions"].values():
                        with np.load(rec["confusion_file"]) as cm:
                            self.assertEqual(cm["refit_confusion"].shape, (196, 196))
                            self.assertEqual(cm["fixed_confusion"].sum(), 196)
                    self.assertNotIn("forward", model.__dict__)
                    self.assertFalse(backbone.blocks[2]._forward_pre_hooks)


if __name__ == "__main__":
    unittest.main(verbosity=2)
