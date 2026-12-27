# Can selected positional features restore performance on Oxford-IIIT Pet?

Restoring the selected SAE features at their original patch locations gave higher segmentation mIoU than either control in all 20 combinations of five models and four SAEs. Placement was more variable. On AugReg, segmentation reached 91.38 mIoU, but the pooled head tracked only 16.69% of the vertical move and 0.90% of the horizontal move on average.

[Condition scores](tables/scores.csv) · [Paired differences](tables/contrasts.csv) · [Feature overlap](tables/axis_overlap.csv) · [Per-image outputs](outputs/) · [ImageNet results](../../../imagenet1k_val/rope_interventions/w7_sufficiency/README.md)

## What changed in the model?

We ran the same input twice. The donor used the original positional embeddings. The recipient had zero positional embeddings for image patches and kept its prefix embeddings. At the input to block 2, we replaced the selected features' contribution to each recipient patch with their contribution to the corresponding donor patch. The rest of the recipient residual and its prefix tokens stayed in place.

The matched control transfers the same number of features matched on firing rate and activation mass. The candidates exclude the union of row and column features. The shuffled control uses the selected donor features but applies a fixed permutation to their patch locations. The results support a role for both feature selection and patch location in segmentation. The intact donor supplies information for each input, so the test alone cannot show that the recipient can reconstruct it independently.

## Segmentation with both axes selected

The intervention columns average four SAEs (top-64 or top-96, 5× or 8× expansion). Brackets give the minimum and maximum across those configurations. The baselines are shared. All values are mIoU points.

| Model | Intact | No patch PE | Selected [range] | Matched | Shuffled |
|---|---:|---:|---:|---:|---:|
| Supervised | 93.9 | 48.1 | 92.6 [92.4, 92.8] | 52.5 | 50.9 |
| DeiT-III | 92.6 | 50.6 | 93.2 [93.1, 93.4] | 53.8 | 55.5 |
| DINO | 96.7 | 92.2 | 96.3 [96.2, 96.3] | 92.2 | 85.9 |
| SAM | 96.4 | 53.2 | 95.9 [95.7, 96.2] | 58.0 | 59.4 |
| AugReg | 94.9 | 53.7 | 91.4 [91.0, 91.6] | 57.2 | 60.4 |

## Do the features restore movement along the selected axis?

Each cell gives **vertical / horizontal** displacement from the frozen pooled head as a percentage of the true move. A score of 100 means the average predicted movement matched the true displacement. A negative score means the prediction moved the other way on average. With patch positional embeddings set to zero, pooled tracking was within 0.01 points of zero on both axes for every model.

| Model | Intact | Both | Row selection | Column selection | JSONs |
|---|---:|---:|---:|---:|---|
| Supervised | 71.85 / 47.44 | 42.84 / 20.92 | 44.25 / 0.25 | 0.11 / 12.70 | [both](pets_supervised_224_both_full_5ff306f869.json) · [row](pets_supervised_224_row_full_5ff306f869.json) · [column](pets_supervised_224_column_full_5ff306f869.json) |
| DeiT-III | 96.21 / 67.25 | 88.64 / 35.53 | 104.45 / 2.50 | 3.91 / 48.07 | [both](pets_deit3_224_both_full_5ff306f869.json) · [row](pets_deit3_224_row_full_5ff306f869.json) · [column](pets_deit3_224_column_full_5ff306f869.json) |
| DINO | 95.00 / 90.04 | 98.19 / 102.96 | 104.95 / 24.03 | 39.22 / 104.72 | [both](pets_dino_224_both_full_5ff306f869.json) · [row](pets_dino_224_row_full_5ff306f869.json) · [column](pets_dino_224_column_full_5ff306f869.json) |
| SAM | 94.52 / 92.84 | 91.48 / 102.07 | 76.58 / -0.07 | -0.12 / 122.45 | [both](pets_sam_224_both_full_5ff306f869.json) · [row](pets_sam_224_row_full_5ff306f869.json) · [column](pets_sam_224_column_full_5ff306f869.json) |
| AugReg | 84.40 / 38.90 | 16.69 / 0.90 | 17.63 / 3.04 | -0.13 / 0.78 | [both](pets_augreg_224_both_full_5ff306f869.json) · [row](pets_augreg_224_row_full_5ff306f869.json) · [column](pets_augreg_224_column_full_5ff306f869.json) |

AugReg's horizontal tracking with both axes selected ranged from −11.53% to +11.59% across the four SAEs. Row and column selections can overlap. For DINO with top-96 and 8× expansion, 10 features appear in both the 17-feature row set and the 16-feature column set. The [overlap table](tables/axis_overlap.csv) lists the shared IDs for each SAE.

## Sampling and uncertainty

The frozen 224 px heads scored 3,669 segmentation images, 3,662 valid boxes and 1,000 placement sources per axis. Matching used 200 Pets training images. Each JSON contains the two baselines, three interventions for each of four SAEs and 20 paired differences. The tables give pooled and prefix tracking. The JSONs also include box-centre results and additional movement metrics.

Each contrast is first minus second. Segmentation uses 2,000 paired image bootstraps with pixel-pooled mIoU. Tracking SEs use paired source images. Comparisons reuse the same images, and the errors condition on a single matched draw per configuration. For segmentation with both axes selected, each of the 20 differences against each control exceeded three paired SEs.

## Reproduction

From the repository root, the following NumPy-only replay verifies both [Pets](results.sha256) and [ImageNet](../../../imagenet1k_val/rope_interventions/w7_sufficiency/results.sha256) inventories. It recomputes dense scores and ImageNet accuracy from the saved arrays and checks the SSDC and probe differences against the saved layer scores. Omit `--tables` to verify without writing CSVs.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python project_code/src/experiments/rope/w7_sufficiency_replay.py --tables /tmp/w7-sufficiency
```

The full run used [23ff705](https://github.com/mahmoud-mannes/vit-sae-analysis/commit/23ff705a41baccbf5a419afd9a3c8f05e4751c65) and one A100 PCIe 40 GB. Follow the [W7 environment and input checks](../../../w7_dense_ape/REPRODUCE.md#rerun-the-experiment-on-a-gpu) through the backbone hashes. Use the same 20 external SAE checkpoints. Keep `PYTHONPATH`, `DENSE_DATA`, `W7_SAE_DIR` and `W7_SEL_DIR` set. Provide authorized access to the [official ImageNet validation stream](../../../imagenet1k_val/rope_interventions/w7_sufficiency/README.md#inputs-and-verification). The following commands use fresh output directories and the original full-run settings.

```bash
dest=$(mktemp -d)
export W7_SUFFICIENCY_OUTPUT="$dest/pets"
export W7_IMAGENET_SUFFICIENCY_OUTPUT="$dest/imagenet1k"
python - <<'PY'
import gc
import torch
from experiments.rope.w7_dense_sufficiency import run_model as dense
from experiments.rope.w7_imagenet_sufficiency import run_model as imagenet

for model in ("supervised", "deit3", "dino", "sam", "augreg"):
    for axis in ("both", "row", "column"):
        for run in (dense, imagenet):
            run(model, axis=axis, pilot=False, pilot_images=100)
            gc.collect()
            torch.cuda.empty_cache()
PY
```

Paths in the published JSON files are relative to the repository root. The `sae/` entries identify external inputs. Each NPZ retains the original GPU run's bytes.
