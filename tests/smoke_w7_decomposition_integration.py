"""Offline integration check using a tiny random ViT and synthetic scene images."""
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "project_code" / "src"))


def main():
    from transformers import ViTConfig, ViTForImageClassification
    from SAE.sae import SAE
    from dense_prediction.backbones import Backbone
    from dense_prediction.scenes import Scenes, SceneHead
    from experiments.rope import w7_dense_decomposition as runner

    torch.manual_seed(4)
    rng = np.random.default_rng(4)
    model = ViTForImageClassification(ViTConfig(
        image_size=224, patch_size=16, hidden_size=32, num_hidden_layers=3,
        num_attention_heads=4, intermediate_size=64,
    )).eval()
    backbone = Backbone("supervised", model, "transformers", "ape", (0.5,)*3, (0.5,)*3)
    data = Scenes(
        images={split: rng.integers(0, 256, (4, 224, 224, 3), dtype=np.uint8)
                for split in ("train", "val")},
        labels={split: rng.integers(1, 4, (4, 224, 224), dtype=np.uint8)
                for split in ("train", "val")},
    )
    head = SceneHead(rng.normal(size=(150, 32)).astype("float32"),
                     np.zeros(150, dtype="float32"))
    sae = SAE(32, 80, architecture="topk", k=4).eval()
    with tempfile.TemporaryDirectory() as folder, \
         patch.object(runner.dense, "_load_data", return_value=data), \
         patch.object(runner.dense.dense_backbones, "load_backbone", return_value=backbone), \
         patch.object(runner.dense, "_head", return_value=(head, 224, Path("synthetic.npz"))), \
         patch.object(runner.w7, "load_sae_and_features", return_value=(sae, [1], "synthetic.pt", "sel.json")), \
         patch.object(runner.w7, "load_top_features", return_value=[1, 2]):
        result = runner.run_model(
            "supervised", dataset="ade20k", sae_configs=[(64, 5)], pilot=True,
            pilot_images=4, batch_size=2, latent_stat_images=4, decomposition_images=4,
            output_dir=folder, conditions=["embed_mean", "embed_centered", "pos_zero",
                "pos_zero_err", "embed_zero_pos_zero", "embed_zero_pos_zero_err", "patch_none", "patch_global", "patch_image", "patch_other_image",
                "patch_position", "patch_position_perm", "patch_image_position", "patch_error_perm"],
        )
        assert "patch_position__top64_5x_minus_patch_position_perm__top64_5x" in result["primary_pairwise_controls"]
        assert "pos_zero_err__top64_5x_minus_patch_error_perm__top64_5x" in result["primary_pairwise_controls"]
        assert "embed_zero_pos_zero_err__top64_5x_minus_embed_zero_pos_zero__top64_5x" in result["primary_pairwise_controls"]
        assert "pos_zero_err__top64_5x_minus_embed_zero_pos_zero_err__top64_5x" in result["primary_pairwise_controls"]
        assert all(Path(p).is_file() for p in result["output_arrays"].values())
    print("Synthetic ViT + SAE + dense scoring integration passed.", flush=True)






def pet_smoke():
    from transformers import ViTConfig, ViTForImageClassification
    from SAE.sae import SAE
    from dense_prediction.backbones import Backbone
    from dense_prediction.pets import Pets
    from dense_prediction.suite import Heads
    from experiments.rope import w7_dense_decomposition as runner

    rng = np.random.default_rng(8)
    model = ViTForImageClassification(ViTConfig(image_size=224, patch_size=16, hidden_size=32,
        num_hidden_layers=3, num_attention_heads=4, intermediate_size=64)).eval()
    backbone = Backbone("supervised", model, "transformers", "ape", (0.5,)*3, (0.5,)*3)
    data = Pets(
        images=rng.integers(0, 256, (8, 224, 224, 3), dtype=np.uint8),
        masks=rng.integers(1, 4, (8, 224, 224), dtype=np.uint8),
        thumbs=rng.integers(0, 256, (8, 128, 128, 3), dtype=np.uint8),
        centres=np.full((8, 2), 0.5, dtype="float32"), valid=np.ones(8, dtype=bool),
        parts={"train": np.arange(4), "dev": np.arange(4), "test": np.arange(4, 8)},
    )
    zeros = lambda *shape: np.zeros(shape, dtype="float32")
    head = Heads(zeros(32), zeros(), zeros(2, 32, 2), zeros(2, 2), zeros(2), zeros(2),
                 zeros(2, 32, 2), zeros(2, 2), zeros(2), zeros(2))
    sae = SAE(32, 80, architecture="topk", k=4).eval()
    with tempfile.TemporaryDirectory() as folder, \
         patch.object(runner.dense, "_load_data", return_value=data), \
         patch.object(runner.dense.dense_backbones, "load_backbone", return_value=backbone), \
         patch.object(runner.dense, "_head", return_value=(head, 224, Path("synthetic.npz"))), \
         patch.object(runner.w7, "load_sae_and_features", return_value=(sae, [1], "synthetic.pt", "sel.json")), \
         patch.object(runner.w7, "load_top_features", return_value=[1, 2]):
        result = runner.run_model("supervised", dataset="pets", sae_configs=[(64, 5)], pilot=True,
            pilot_images=4, batch_size=2, latent_stat_images=4, decomposition_images=4,
            output_dir=folder, conditions=["recon", "recon_err", "pos_zero", "rand_uniform", "rand_matched_0", "rand_matched_0_err", "pos_mean_err", "pos_resample_diffpos_err", "embed_perm", "pos_zero_err", "patch_image", "patch_other_image",
                                            "patch_error_perm", "embed_zero_pos_zero", "embed_zero_pos_zero_err", "pos_resample_samepos_err"])
        assert "placement" in result["conditions"]["patch_other_image__top64_5x"]["metrics"]
    print("Synthetic Pet placement and donor integration passed.", flush=True)


if __name__ == "__main__":
    main()
    pet_smoke()
