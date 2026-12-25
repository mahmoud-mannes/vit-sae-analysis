"""Run with python tests/smoke_w7_decomposition.py [--real] [--model supervised]."""
import argparse
from contextlib import nullcontext
from pathlib import Path
import sys
import traceback
import unittest

import torch
from torch import nn

SRC = Path(__file__).resolve().parents[1] / "project_code" / "src"
sys.path.insert(0, str(SRC))
# Import the helper without importing the model/data stack.
from experiments.rope import w7_decomposition_core as core


class DecompositionSmoke(unittest.TestCase):
    def test_streaming_means(self):
        x = torch.arange(60, dtype=torch.float32).reshape(5, 4, 3)
        acc = core.ErrorMeans()
        acc.update(x[:2])
        acc.update(x[2:])
        mu, pos = acc.finish()
        torch.testing.assert_close(mu + pos, x.mean(0))
        torch.testing.assert_close(pos.mean(0), torch.zeros(3))
        self.assertEqual(acc.n, 5)

    def test_components_and_permutation(self):
        g = torch.Generator().manual_seed(7)
        x = torch.randn(4, 9, 5, generator=g)
        acc = core.ErrorMeans()
        acc.update(torch.randn(8, 9, 5, generator=g))
        means = acc.finish()
        c = lambda mode: core.correction(x, means, mode, seed=12)
        torch.testing.assert_close(c("position") + c("image") - c("global"), c("image_position"))
        torch.testing.assert_close(c("position").mean(1), c("global").mean(1))
        self.assertFalse(torch.equal(c("position"), c("position_perm")))
        torch.testing.assert_close(c("position").mean(1), c("position_perm").mean(1))
        torch.testing.assert_close(c("full"), x)
        torch.testing.assert_close(c("none"), torch.zeros_like(x))

    def test_full_error_patch_shuffle(self):
        x = torch.arange(3 * 9 * 4, dtype=torch.float32).reshape(3, 9, 4)
        shuffled = core.correction(x, None, "error_perm", seed=12)
        order = core.permutation(9, 12, x.device)
        torch.testing.assert_close(shuffled, x[:, order])
        torch.testing.assert_close(shuffled[:, torch.argsort(order)], x)
        self.assertFalse(torch.equal(shuffled, x))

    def test_donors_are_other_sources_same_view(self):
        idx = core.donor_indices(12, 4, "cpu")
        self.assertEqual(idx.tolist(), [8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6, 7])
        x = torch.arange(12.).reshape(12, 1, 1).expand(-1, 3, 2)
        means = (torch.zeros(1, 2), torch.zeros(3, 2))
        torch.testing.assert_close(core.correction(x, means, "other_image", group=4), x[idx])
        with self.assertRaisesRegex(ValueError, "complete source groups"):
            core.donor_indices(4, 4, "cpu")

    def test_full_edit_matches_w7_and_hook_removed(self):
        class IdentitySAE:
            def preactivation(self, x): return x
            def _apply_sparsity(self, x): return x
            def decode(self, x): return x * 0.5
        block = nn.Identity()
        x = torch.randn(3, 5, 4)
        sae = IdentitySAE()
        features = torch.tensor([1, 3])
        z = x.clone()
        z[:, :, features] = 0
        expected = sae.decode(z) + (x - sae.decode(x))
        with core.DecomposedEdit(block, sae, features, 1, None, "full"):
            torch.testing.assert_close(block(x), expected)
        torch.testing.assert_close(block(x), x)
        self.assertFalse(block._forward_pre_hooks)

    def test_timm_pe_restore(self):
        class FakeViT(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("pe", torch.randn(1, 5, 3))
            def _pos_embed(self, x):
                return x + self.pe
        model = FakeViT().eval()
        x = torch.randn(2, 5, 3)
        original = model._pos_embed(x)
        with core.patch_pe(model, "timm", 1, "mean"):
            out = model._pos_embed(x)
            torch.testing.assert_close(out[:, :1], original[:, :1])
            torch.testing.assert_close(out[:, 1:] - x[:, 1:], model.pe[:, 1:].mean(1, keepdim=True).expand(2, 4, 3))
        with core.patch_pe(model, "timm", 1, "centered"):
            centered = model._pos_embed(x)
        torch.testing.assert_close(centered[:, 1:] + model.pe[:, 1:].mean(1, keepdim=True), original[:, 1:])
        torch.testing.assert_close(model._pos_embed(x), original)
        self.assertNotIn("_pos_embed", model.__dict__)


def architecture_smoke():
    """Exercise real embedding implementations with random weights, no downloads."""
    from types import SimpleNamespace
    from transformers import ViTConfig, ViTForImageClassification
    from timm.models.vision_transformer import VisionTransformer

    hf = ViTForImageClassification(ViTConfig(image_size=224, patch_size=16, hidden_size=32,
                                            num_hidden_layers=2, num_attention_heads=4,
                                            intermediate_size=64)).eval()
    timm_model = VisionTransformer(img_size=224, patch_size=16, embed_dim=32, depth=2,
                                   num_heads=4, dynamic_img_size=True).eval()
    with torch.no_grad():
        for model, source in ((hf, "transformers"), (timm_model, "timm")):
            for size in (224, 320):
                x = torch.randn(2, 3, size, size)
                def forward():
                    if source == "transformers":
                        return model.vit.embeddings(x, interpolate_pos_encoding=size != 224)
                    return model._pos_embed(model.patch_embed(x))
                original = forward()
                with core.patch_pe(model, source, 1, "mean"):
                    mean = forward()
                with core.patch_pe(model, source, 1, "centered"):
                    centered = forward()
                with core.patch_pe(model, source, 1, "zero"):
                    zero = forward()
                torch.testing.assert_close(mean[:, :1], original[:, :1])
                torch.testing.assert_close(centered[:, 1:] + mean[:, 1:] - zero[:, 1:],
                                           original[:, 1:], atol=2e-6, rtol=2e-5)
                torch.testing.assert_close(forward(), original)
                print(f"PE architecture check passed: {source}, {size}px", flush=True)


def real_smoke(args):
    from experiments.rope.w7_dense_decomposition import run_model
    print("Running real dense smoke test. Local data, frozen heads and SAE files are required.", flush=True)
    result = run_model(args.model, dataset=args.dataset, resolution=224, axis="both",
                       sae_configs=[(64, 5)], pilot=True, pilot_images=args.images,
                       latent_stat_images=args.images, decomposition_images=args.images,
                       output_dir=args.output, conditions=[
                           "embed_zero", "embed_mean", "embed_centered", "pos_zero", "pos_zero_err",
                           "patch_none", "patch_global", "patch_image", "patch_other_image",
                           "patch_position", "patch_position_perm", "patch_image_position",
                       ])
    names = [k.split("__")[0] for k in result["conditions"]]
    for required in ("intact", "embed_mean", "pos_zero_err", "patch_other_image", "patch_position_perm"):
        if required not in names:
            raise AssertionError(f"Missing condition {required}; got {names}")
    for key in ("model", "dataset", "axis", "protocol", "output_arrays", "primary_pairwise_controls"):
        if key not in result:
            raise AssertionError(f"Missing JSON field {key}")
    print(f"Real smoke passed. Results: {result['result_file']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", action="store_true")
    parser.add_argument("--architectures", action="store_true")
    parser.add_argument("--model", default="supervised")
    parser.add_argument("--dataset", choices=["pets", "ade20k"], default="pets")
    parser.add_argument("--images", type=int, default=8)
    parser.add_argument("--output", default="w7_decomposition_smoke")
    args = parser.parse_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(DecompositionSmoke)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        sys.exit(1)
    if args.architectures:
        try:
            architecture_smoke()
        except Exception:
            traceback.print_exc()
            sys.exit(1)
    if args.real:
        try:
            real_smoke(args)
        except Exception:
            print("Real smoke failed. Full traceback follows.", file=sys.stderr, flush=True)
            traceback.print_exc()
            sys.exit(1)
