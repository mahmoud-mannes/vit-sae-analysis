"""CPU smoke checks for W7 sufficiency. Requires the repository Python dependencies."""
from pathlib import Path
import sys
import unittest

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "project_code" / "src"))
from SAE.sae import SAE
from experiments.rope.w7_sufficiency_core import transfer, paired_restore
from experiments.rope import w7_decomposition_core as core


class SufficiencySmoke(unittest.TestCase):
    def test_axis_selection(self):
        import json
        import tempfile
        from SAE_causal.feature_ablation import load_top_features

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "selectivity.json"
            path.write_text(json.dumps({"APE_layer_2": {"0": [3, 7], "1": [5, 7]}}), encoding="utf-8")
            self.assertEqual(load_top_features(str(path), "APE", 2, "both"), [3, 7, 5])
            self.assertEqual(load_top_features(str(path), "APE", 2, "row"), [3, 5])
            self.assertEqual(load_top_features(str(path), "APE", 2, "column"), [7])

    def test_selected_difference_and_prefix(self):
        torch.manual_seed(1)
        sae = SAE(8, 16, architecture="topk", k=4).eval()
        x = torch.randn(3, 6, 8)
        features = torch.tensor([1, 4, 9])
        z = sae._apply_sparsity(sae.preactivation(x[:, 2:]))
        target = torch.randn(3, 4, 3)
        with torch.no_grad():
            result, delta = transfer(x, target, sae, features, 2)
            edited = z.clone()
            edited[:, :, features] = target
            expected = sae.decode(edited) + (x[:, 2:] - sae.decode(z))
            torch.testing.assert_close(result[:, 2:], expected)
            torch.testing.assert_close(result[:, :2], x[:, :2])
            same, zero = transfer(x, z.index_select(-1, features), sae, features, 2)
            torch.testing.assert_close(same, x)
            torch.testing.assert_close(zero, torch.zeros_like(zero))
            shuffled, _ = transfer(x, target, sae, features, 2, True, 7)
            order = core.permutation(4, 7, x.device)
            expected_shuffle, _ = transfer(x, target[:, order], sae, features, 2)
            torch.testing.assert_close(shuffled, expected_shuffle)
            with self.assertRaisesRegex(ValueError, "incompatible"):
                transfer(x, target[:1], sae, features, 2)

    def test_paired_forward(self):
        from timm.models.vision_transformer import VisionTransformer
        from dense_prediction.backbones import Backbone
        torch.manual_seed(2)
        model = VisionTransformer(img_size=224, patch_size=16, embed_dim=32, depth=3,
                                  num_heads=4, dynamic_img_size=True).eval()
        backbone = Backbone("test", model, "timm", "ape", (0.5,)*3, (0.5,)*3)
        sae = SAE(32, 80, architecture="topk", k=4).eval()
        x = torch.randn(4, 3, 224, 224)
        with torch.no_grad():
            intact = backbone.features(x)
            with core.patch_pe(model, "timm", 1, "zero"):
                no_pe = backbone.features(x)
            norms = dict(sum_squared=0., patches=0)
            for indices in ([1, 2], [3, 4], [5, 6]):
                for shuffled in (False, True):
                    with paired_restore(backbone, sae, indices, shuffled, 0, norms):
                        out = backbone.features(x)
                    self.assertEqual(out.shape, intact.shape)
                    self.assertFalse(torch.allclose(out, no_pe))
            torch.testing.assert_close(backbone.features(x), intact)
            self.assertNotIn("forward", model.__dict__)
            self.assertFalse(backbone.blocks[2]._forward_pre_hooks)
            self.assertEqual(norms["patches"], 6 * 4 * 196)

    def test_hf_forward(self):
        from transformers import ViTConfig, ViTForImageClassification
        from dense_prediction.backbones import Backbone
        model = ViTForImageClassification(ViTConfig(image_size=224, patch_size=16,
            hidden_size=32, num_hidden_layers=3, num_attention_heads=4, intermediate_size=64)).eval()
        backbone = Backbone("test", model, "transformers", "ape", (0.5,)*3, (0.5,)*3)
        sae = SAE(32, 80, architecture="topk", k=4).eval()
        x = torch.randn(2, 3, 320, 320)
        with torch.no_grad():
            original = backbone.features(x)
            with paired_restore(backbone, sae, [1, 2]):
                restored = backbone.features(x)
            self.assertEqual(restored.shape, original.shape)
            torch.testing.assert_close(backbone.features(x), original)
            self.assertNotIn("forward", model.__dict__)


if __name__ == "__main__":
    import argparse
    import traceback

    parser = argparse.ArgumentParser()
    parser.add_argument("--real", action="store_true", help="also run the real dense pipeline")
    parser.add_argument("--model", default="supervised")
    parser.add_argument("--dataset", choices=["pets", "ade20k"], default="pets")
    parser.add_argument("--axis", choices=["both", "row", "column"], default="both")
    parser.add_argument("--images", type=int, default=8)
    parser.add_argument("--output", default="w7_sufficiency_smoke")
    args = parser.parse_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(SufficiencySmoke)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        sys.exit(1)
    if args.real:
        try:
            from experiments.rope.w7_dense_sufficiency import run_model
            output = run_model(args.model, dataset=args.dataset, axis=args.axis,
                sae_configs=[(64, 5)], pilot=True, pilot_images=args.images,
                latent_stat_images=args.images, output_dir=args.output)
            assert len(output["conditions"]) == 5
            assert len(output["primary_pairwise_controls"]) == 5
            print(f"Real smoke passed. Results: {output['result_file']}", flush=True)
        except Exception:
            print("Real sufficiency smoke failed. Full traceback follows.", file=sys.stderr, flush=True)
            traceback.print_exc()
            sys.exit(1)
