"""Offline checks for ImageNet sufficiency using tiny ViTs and synthetic images."""
from contextlib import nullcontext
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "project_code" / "src"))
from dense_prediction.backbones import Backbone
from SAE.sae import SAE
from experiments.rope import w7_imagenet_sufficiency as runner
from experiments.rope import w7_sufficiency_readouts as readouts
from experiments.rope.w7_sufficiency_core import paired_restore
from main.load_models import get_patch_embed_conv


def hf_backbone():
    from transformers import ViTConfig, ViTForImageClassification
    model = ViTForImageClassification(ViTConfig(image_size=32, patch_size=16,
        hidden_size=32, num_hidden_layers=3, num_attention_heads=4,
        intermediate_size=64, num_labels=1000)).eval()
    return Backbone("supervised", model, "transformers", "ape", (), ())


class ImageNetSufficiencySmoke(unittest.TestCase):
    def test_preflight_paths(self):
        import json
        with tempfile.TemporaryDirectory() as folder, \
             patch.object(runner.w7, "SAE_DIR", Path(folder) / "sae"), \
             patch.object(runner.w7, "SEL_DIR", Path(folder) / "selectivity"):
            with self.assertRaisesRegex(FileNotFoundError, "missing SAE checkpoint"):
                runner._check_files("supervised", [(64, 5)], "row")
            checkpoint = runner.w7.sae_checkpoint_file(1, 64, 5)
            checkpoint.parent.mkdir(parents=True)
            checkpoint.touch()
            selectivity = runner.w7.SEL_DIR / "original_results" / "top_selective_features_per_position_residual.json"
            selectivity.parent.mkdir(parents=True)
            selectivity.write_text(json.dumps({"APE_layer_2": {"0": [1, 2]}}), encoding="utf-8")
            runner._check_files("supervised", [(64, 5)], "row")
            runner._check_files("supervised", [(64, 5)], "column")
    def test_cache(self):
        class Processor:
            def __call__(self, images, return_tensors):
                return {"pixel_values": torch.from_numpy(np.array(images)).permute(2, 0, 1)[None].float()}
        dataset = [{"image": Image.new("RGB", (32, 32), (i, 0, 0)), "label": i} for i in range(7)]
        with tempfile.TemporaryDirectory() as folder:
            images, labels = readouts.cache_images(dataset, Processor(), "transformers", 7, folder, 3)
            self.assertEqual(images.shape, (7, 3, 32, 32))
            np.testing.assert_array_equal(labels, np.arange(7))
            np.testing.assert_array_equal(images[:, 0, 0, 0], labels)
            del images

    def test_paired_rpi(self):
        torch.manual_seed(1)
        backbone = hf_backbone()
        sae = SAE(32, 80, architecture="topk", k=4).eval()
        state = {"active": False}
        seen = []
        with torch.inference_mode(), readouts.seeded_rpi(backbone, 42, state), \
             paired_restore(backbone, sae, [1, 2], donor_state=state):
            handle = get_patch_embed_conv(backbone.model, backbone.source).register_forward_hook(
                lambda _m, _i, out: seen.append(out.clone()))
            try:
                for _ in range(2):
                    readouts.forward(backbone, np.random.default_rng(4).normal(size=(2, 3, 32, 32)).astype("float32"))
            finally:
                handle.remove()
        self.assertEqual(len(seen), 4)
        torch.testing.assert_close(seen[0], seen[1])
        torch.testing.assert_close(seen[2], seen[3])
        self.assertFalse(state["active"])
        self.assertNotIn("forward", backbone.model.__dict__)

    def test_complete_runner(self):
        torch.manual_seed(2)
        backbone = hf_backbone()
        sae = SAE(32, 80, architecture="topk", k=4).eval()
        rng = np.random.default_rng(3)
        images = rng.normal(size=(10, 3, 32, 32)).astype("float32")
        labels = np.arange(10, dtype=np.int64)
        with tempfile.TemporaryDirectory() as folder, \
             patch.object(runner, "_check_files"), \
             patch.object(runner, "load_backbone", return_value=(backbone, None)), \
             patch.object(runner.w7, "imagenet_dataset", return_value=None), \
             patch.object(readouts, "cache_images", return_value=(images, labels)), \
             patch.object(runner.w7, "load_sae_and_features", return_value=(sae, [1, 2], "sae.pt", "sel.json")), \
             patch.object(runner.w7, "load_top_features", return_value=[1, 2, 3]):
            result = runner.run_model("supervised", axis="row", sae_configs=[(64, 5)],
                accuracy_images=8, ssdc_images=6, probe_images=10, latent_stat_images=5,
                probe_passes=2, probe_batch_size=8, batch_size=3, output_dir=folder, device="cpu")
            self.assertEqual(len(result["conditions"]), 5)
            self.assertEqual(len(result["primary_pairwise_controls"]), 5)
            self.assertTrue(Path(result["result_file"]).is_file())
            self.assertTrue(all(Path(p).is_file() for p in result["output_arrays"].values()))
            zero = result["conditions"]["embed_zero"]
            restored = result["conditions"]["restore_positional__top64_5x"]
            np.testing.assert_allclose(zero["ssdc_by_layer"][:2], restored["ssdc_by_layer"][:2], atol=1e-7)
            for layer in range(3):
                self.assertEqual(set(restored["probes"][str(layer)]), {"exact", "row", "column"})
            self.assertEqual(restored["top1"]["images"], 8)
            self.assertNotIn("forward", backbone.model.__dict__)

    def test_timm_dino_runner(self):
        from timm.models.vision_transformer import VisionTransformer
        torch.manual_seed(5)
        model = VisionTransformer(img_size=32, patch_size=16, embed_dim=32, depth=3,
                                  num_heads=4, num_classes=0, dynamic_img_size=True).eval()
        backbone = Backbone("dino", model, "timm", "ape", (), ())
        sae = SAE(32, 80, architecture="topk", k=4).eval()
        images = np.random.default_rng(5).normal(size=(8, 3, 32, 32)).astype("float32")
        with tempfile.TemporaryDirectory() as folder, \
             patch.object(runner, "_check_files"), \
             patch.object(runner, "load_backbone", return_value=(backbone, None)), \
             patch.object(runner.w7, "imagenet_dataset", return_value=None), \
             patch.object(readouts, "cache_images", return_value=(images, np.arange(8))), \
             patch.object(runner.w7, "load_sae_and_features", return_value=(sae, [1], "sae.pt", "sel.json")), \
             patch.object(runner.w7, "load_top_features", return_value=[1, 2]):
            result = runner.run_model("dino", axis="column", sae_configs=[(64, 5)],
                ssdc_images=6, probe_images=8, latent_stat_images=5, probe_layers=[1, 2],
                probe_passes=1, probe_batch_size=8, batch_size=3, output_dir=folder, device="cpu")
            self.assertIn("accuracy_unavailable_reason", result)
            self.assertTrue(all(c["top1"] is None for c in result["conditions"].values()))
            self.assertEqual(set(result["conditions"]["intact"]["probes"]), {"1", "2"})
            self.assertEqual(len(result["conditions"]["intact"]["ssdc_by_layer"]), 3)
            self.assertGreater(result["conditions"]["restore_positional__top64_5x"]["correction_rms_l2_per_patch"]["rpi"], 0)
    def test_dino_no_head(self):
        with self.assertRaisesRegex(ValueError, "DINO has no native"):
            runner.run_model("dino", accuracy_images=10)


if __name__ == "__main__":
    unittest.main(verbosity=2)
