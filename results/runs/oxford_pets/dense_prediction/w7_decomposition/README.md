# W7 decomposition on Oxford-IIIT Pet at 224 px

**Segmentation benefited from restoring the reconstruction error to the patch it came from.** After zeroing the positional SAE latents at block 2, we restored the error either to its original patch or to a different patch using a fixed permutation. The original arrangement gave higher mIoU in all 20 model and SAE combinations. The effect ranged from 2.95 to 36.75 points.

[Scores for 505 conditions](tables/scores.csv) · [Paired comparisons](tables/contrasts.csv) · [Per-image outputs](outputs/) · [Reproduction](#reproduction)

## Does it matter where the error goes?

The reconstruction error is the difference between the block input and its unedited SAE reconstruction. Both interventions restore the prefix error in place. Only the patch errors move. The difference below is `pos_zero_err` minus `patch_error_perm`, in mIoU points ± one paired standard error. The first three columns use the default top-64, 5× SAE.

| Model | Own patch | Shuffled patches | Difference | Difference range over four SAEs |
|---|---:|---:|---:|---:|
| [Supervised](pets_supervised_224_both_full_83f12480bb.json) | 80.28 | 73.67 | 6.61 ± 0.18 | 3.71 to 8.32 |
| [DeiT-III](pets_deit3_224_both_full_83f12480bb.json) | 73.97 | 54.81 | 19.16 ± 0.25 | 15.38 to 19.16 |
| [DINO](pets_dino_224_both_full_83f12480bb.json) | 92.92 | 72.77 | 20.16 ± 0.26 | 20.16 to 36.75 |
| [SAM](pets_sam_224_both_full_83f12480bb.json) | 83.94 | 75.93 | 8.02 ± 0.12 | 3.16 to 8.02 |
| [AugReg](pets_augreg_224_both_full_83f12480bb.json) | 80.75 | 75.56 | 5.19 ± 0.12 | 2.95 to 5.19 |

The frozen pooled head followed a larger signed fraction of the true movement in 7 of 20 vertical comparisons and 8 of 20 horizontal comparisons with the original arrangement. These counts describe settings that share test images. Shuffling also breaks the correspondence between each patch's visual content and its error, so the segmentation difference alone cannot identify absolute position.

To test a fixed spatial pattern, we estimated the mean error at each slot on 1,000 training images. Restoring those means at the correct slots instead of permuting them (`patch_position` minus `patch_position_perm`) gave DINO 4.34–11.34 mIoU points. For each of the other four models the difference was under one point in magnitude.

## What happens to the input position embeddings?

`embed_mean` gives every patch the same mean embedding. For all five models on both axes, the average signed displacement was less than 0.01% of the true move in magnitude. `embed_centered` subtracts that common mean from every embedding and keeps the variation across slots. The table reports vertical / horizontal tracking as percentages of the true displacement.

| Model | Intact | Centered | mIoU with mean only |
|---|---:|---:|---:|
| Supervised | 71.85 / 47.44 | 70.37 / 47.92 | 51.36 |
| DeiT-III | 96.21 / 67.25 | 91.65 / 68.62 | 54.45 |
| DINO | 95.00 / 90.04 | 94.84 / 90.24 | 92.20 |
| SAM | 94.52 / 92.84 | 95.51 / 91.95 | 56.15 |
| AugReg | 84.40 / 38.90 | 80.50 / 32.19 | 53.17 |

## Coverage and paired controls

The run used `axis="both"`, four SAE settings (top-64 or top-96 with 5× or 8× expansion) and the frozen 224 px heads. Each condition scored 3,669 segmentation images, 3,662 valid boxes and 1,000 placement sources. Latent matching used 200 training images. All NPZs retain the original bytes. Paths in the five JSON summaries are relative to the repository root. The SAE checkpoints are external inputs.

Each summary contains 101 conditions, 100 comparisons with intact performance and 58 other pairs. The [runner](../../../../../project_code/src/experiments/rope/w7_dense_decomposition.py) saves predictions for two more pairs per SAE but omits their differences because it does not cache both inputs together. We calculated these 40 differences from the saved arrays and checked them with the original scoring code. They are in [supplemental_pairs.json](supplemental_pairs.json) and marked `supplement` in the paired table.

- `patch_image` minus `patch_other_image` compares the current image's mean patch error with another image's mean.
- `rand_matched_0_err` minus `pos_zero_err` compares the first matched random edit with the positional edit, both with reconstruction error restored.

Each contrast is first minus second. The mIoU errors use 2,000 paired image bootstrap draws with seed 0. Placement and box-centre errors use paired source differences. The random edit uses one draw, so its uncertainty covers images only.

## Reproduction

Run the [CPU replay](../../../../../project_code/src/experiments/rope/w7_decomposition_replay.py) from the repository root with Python and NumPy. It checks [file hashes](results.sha256), source rows, calibration, labels, matched feature exclusion, estimates, differences and standard errors. Omit `--tables` to verify without writing files.

```bash
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python project_code/src/experiments/rope/w7_decomposition_replay.py --tables /tmp/w7-decomposition-tables
```

The GPU run used [commit d0206d2](https://github.com/mahmoud-mannes/vit-sae-analysis/commit/d0206d2244ed706b2c37d913624b7a8136cbd964) and one A100 PCIe 40 GB. Follow the [previous W7 setup](../../../w7_dense_ape/REPRODUCE.md) through the input and model weight checks. Keep the exported data, selectivity and checkpoint directories. The command below uses the existing branch launcher with the same model order and full evaluation settings. Use a fresh output directory to preserve the saved results.

```bash
export HF_HUB_OFFLINE=1
python -m experiments.rope.run_w7_dense_decomposition \
  --models supervised deit3 dino sam augreg --dataset pets --resolution 224 \
  --axis both --output-dir "$(mktemp -d)"
```
