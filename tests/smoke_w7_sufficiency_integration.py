"""Offline end-to-end sufficiency checks with synthetic Pet and ADE20K data."""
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
    from dense_prediction.pets import Pets
    from dense_prediction.scenes import Scenes, SceneHead
    from dense_prediction.suite import Heads
    from experiments.rope import w7_dense_sufficiency as runner

    torch.manual_seed(4)
    rng = np.random.default_rng(4)
    model = ViTForImageClassification(ViTConfig(image_size=224, patch_size=16,
        hidden_size=32, num_hidden_layers=3, num_attention_heads=4, intermediate_size=64)).eval()
    backbone = Backbone("supervised", model, "transformers", "ape", (0.5,)*3, (0.5,)*3)
    sae = SAE(32, 80, architecture="topk", k=4).eval()
    pets = Pets(
        images=rng.integers(0, 256, (8, 224, 224, 3), dtype=np.uint8),
        masks=rng.integers(1, 4, (8, 224, 224), dtype=np.uint8),
        thumbs=rng.integers(0, 256, (8, 128, 128, 3), dtype=np.uint8),
        centres=np.full((8, 2), 0.5, dtype="float32"), valid=np.ones(8, dtype=bool),
        parts={"train": np.arange(4), "dev": np.arange(4), "test": np.arange(4, 8)},
    )
    zeros = lambda *shape: np.zeros(shape, dtype="float32")
    pet_head = Heads(zeros(32), zeros(), zeros(2, 32, 2), zeros(2, 2), zeros(2), zeros(2),
                     zeros(2, 32, 2), zeros(2, 2), zeros(2), zeros(2))
    scenes = Scenes(
        images={s: rng.integers(0, 256, (4, 224, 224, 3), dtype=np.uint8) for s in ("train", "val")},
        labels={s: rng.integers(1, 4, (4, 224, 224), dtype=np.uint8) for s in ("train", "val")},
    )
    scene_head = SceneHead(rng.normal(size=(150, 32)).astype("float32"), zeros(150))
    features = {"both": [1, 2], "row": [1], "column": [2]}
    def load_sae(seed, k, e, device, axis):
        return sae, features[axis], "synthetic.pt", "selectivity.json"

    with tempfile.TemporaryDirectory() as folder, \
         patch.object(runner.dense.dense_backbones, "load_backbone", return_value=backbone), \
         patch.object(runner.w7, "load_sae_and_features", side_effect=load_sae), \
         patch.object(runner.w7, "load_top_features", return_value=[1, 2]):
        for dataset, data, head, axes in (
            ("pets", pets, pet_head, ("both", "row", "column")),
            ("ade20k", scenes, scene_head, ("both",)),
        ):
            with patch.object(runner.dense, "_load_data", return_value=data), \
                 patch.object(runner.dense, "_head", return_value=(head, 224, Path("synthetic.npz"))):
                for axis in axes:
                    result = runner.run_model("supervised", dataset=dataset, axis=axis,
                        sae_configs=[(64, 5)], pilot=True, pilot_images=4, batch_size=2,
                        latent_stat_images=4, output_dir=folder)
                    assert result["axis"] == axis
                    assert result["saes"]["top64_5x"]["positional_features"] == features[axis]
                    assert len(result["conditions"]) == 5
                    assert len(result["primary_pairwise_controls"]) == 5
                    assert result["conditions"]["restore_positional__top64_5x"]["correction_patches_scored"] > 0
                    assert Path(result["result_file"]).is_file()
                    assert all(Path(p).is_file() for p in result["output_arrays"].values())
                    assert "forward" not in model.__dict__
                    print(f"PASS {dataset} axis={axis}", flush=True)
    print("All synthetic sufficiency integration checks passed.", flush=True)


if __name__ == "__main__":
    main()