# Dense prediction with frozen heads at 224 px

Baselines for our ten models on Oxford-IIIT Pet. Each task has one linear head per model, trained on the unedited model and then frozen. The protocol, the checks and the reading rules were written before the run and are in [the suite's README](../../../../project_code/src/dense_prediction/README.md).

**How well a model recovers depends on the task.** With rotations off in blocks 0–5 only, naver ViT-B gets back to 91.58 mIoU (93.00 intact). Its frozen position head follows only 9.5% of a move along the columns (74.5% intact).

Values are means ± one standard error over test images. Losses are paired by image.

## Segmentation

| Model | Intact mIoU | Lost without position | Lost after recovery (off in 0-5) |
| --- | --- | --- | --- |
| RoPE-B (naver) | 93.00 | 17.92 ± 0.32 | 1.42 ± 0.13 |
| RoPE-S (naver) | 89.09 | 20.39 ± 0.35 | 8.93 ± 0.27 |
| RoPE-B (reg1-gap) | 93.13 | 44.67 ± 0.35 | 16.29 ± 0.33 |
| RoPE-B (DINOv3) | 98.08 | 15.00 ± 0.28 | 0.77 ± 0.08 |
| RoPE+APE-B (naver) | 93.22 | 28.13 ± 0.39 |  |
| APE-B (supervised) | 93.87 | 46.39 ± 0.39 |  |
| APE-B (AugReg) | 94.87 | 41.70 ± 0.39 |  |
| APE-B (SAM) | 96.37 | 43.96 ± 0.36 |  |
| APE-B (DeiT-III) | 92.64 | 42.06 ± 0.35 |  |
| APE-B (DINO) | 96.68 | 4.43 ± 0.13 |  |

- Without position every model loses mIoU: 15.0 to 44.7 points for the RoPE models, 28.1 for the hybrid and 4.4 to 46.4 for the APE models. The two families overlap.
- After recovery DINOv3 is 0.8 points below intact and naver ViT-B 1.4. ViT-S is 8.9 below and reg1-gap 16.3.
- A per-patch head already knows each token's place, so this task mostly tests content.

## Placement

The same pet appears at two places on a plain canvas, four patches apart. The table gives the share of that move that the frozen head follows, in %. Without position it has to be 0, because both images contain the same patches, and it is 0.0 for every model.

| Model | Intact, rows | Intact, columns | Recovery, rows | Recovery, columns |
| --- | --- | --- | --- | --- |
| RoPE-B (naver) | 87.6 ± 0.3 | 74.5 ± 0.4 | 70.0 ± 0.7 | 9.5 ± 0.4 |
| RoPE-S (naver) | 93.9 ± 0.5 | 78.0 ± 0.6 | 30.5 ± 0.5 | -1.0 ± 0.4 |
| RoPE-B (reg1-gap) | 69.2 ± 0.4 | 72.2 ± 0.4 | -5.8 ± 0.3 | 18.4 ± 0.2 |
| RoPE-B (DINOv3) | 101.5 ± 0.1 | 102.0 ± 0.2 | 89.0 ± 0.4 | 69.5 ± 0.4 |
| RoPE+APE-B (naver) | 86.5 ± 0.3 | 52.6 ± 0.4 |  |  |
| APE-B (supervised) | 71.9 ± 0.3 | 47.4 ± 0.3 |  |  |
| APE-B (AugReg) | 84.4 ± 0.4 | 38.9 ± 0.3 |  |  |
| APE-B (SAM) | 94.5 ± 0.2 | 92.8 ± 0.2 |  |  |
| APE-B (DeiT-III) | 96.2 ± 0.4 | 67.2 ± 0.4 |  |  |
| APE-B (DINO) | 95.0 ± 0.2 | 90.0 ± 0.3 |  |  |

- After recovery, columns come back worse than rows on naver ViT-B, ViT-S and DINOv3. On reg1-gap neither does.
- A drop means that the frozen head no longer finds the position. Whether a head trained during recovery still could is a separate run.

| RoPE+APE-B (naver) | mIoU | Tracking, rows | Tracking, columns |
| --- | --- | --- | --- |
| Intact | 93.22 | 86.5 ± 0.3 | 52.6 ± 0.4 |
| Learned embedding off | 93.59 | 25.2 ± 0.2 | 18.8 ± 0.3 |
| Rotations off | 75.32 | 36.7 ± 0.7 | 2.7 ± 0.8 |
| Both off | 65.09 | 0.0 ± 0.0 | 0.0 ± 0.0 |

On the RoPE+APE model, segmentation depends on the rotations and not on the learned embedding. Following a move needs both.

## Box centre

| Model | Gain over a constant, y | Error intact, y | Error without position, y | Error after refit, y | Gain over a constant, x | Error intact, x | Error without position, x | Error after refit, x |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| RoPE-B (naver) | 0.52 ± 0.04 | 4.24 | 5.39 | 4.70 | -0.18 ± 0.03 (not usable) | 6.64 | 7.46 | 6.47 |
| RoPE-S (naver) | 0.19 ± 0.01 | 4.56 | 4.68 | 4.73 | -0.01 ± 0.01 (not usable) | 6.47 | 6.51 | 6.46 |
| RoPE-B (reg1-gap) | 0.55 ± 0.04 | 4.20 | 5.40 | 4.64 | -0.24 ± 0.04 (not usable) | 6.70 | 7.30 | 6.51 |
| RoPE-B (DINOv3) | 1.39 ± 0.07 | 3.36 | 9.70 | 4.54 | 1.75 ± 0.09 | 4.71 | 8.91 | 6.44 |
| RoPE+APE-B (naver) | 0.59 ± 0.04 | 4.16 | 5.07 | 4.62 | -0.24 ± 0.03 (not usable) | 6.70 | 7.08 | 6.50 |
| APE-B (supervised) | 0.20 ± 0.01 | 4.55 | 4.70 | 4.64 | -0.03 ± 0.01 (not usable) | 6.49 | 6.49 | 6.51 |
| APE-B (AugReg) | 0.27 ± 0.02 | 4.48 | 4.67 | 4.63 | -0.04 ± 0.01 (not usable) | 6.50 | 6.50 | 6.50 |
| APE-B (SAM) | 1.15 ± 0.05 | 3.60 | 5.22 | 4.56 | -0.18 ± 0.03 (not usable) | 6.64 | 6.90 | 6.49 |
| APE-B (DeiT-III) | 0.33 ± 0.02 | 4.42 | 4.71 | 4.71 | -0.02 ± 0.01 (not usable) | 6.48 | 6.51 | 6.46 |
| APE-B (DINO) | 1.12 ± 0.05 | 3.63 | 5.44 | 4.55 | -0.22 ± 0.04 (not usable) | 6.68 | 6.89 | 6.50 |

Box centre is a weak test of position on this data, because most pets sit near the middle of the image. On the columns, nine of the ten intact models do no better than a constant guess. On the rows, heads refitted without any position are only 0.1 to 1.2 points of the image height worse than the intact ones. Please use `placement` for claims about position.

## Checks

All 36 checks pass.

- mIoU on naver ViT-B and ViT-S is within 0.03 points of the P4 runs, intact, without position and after recovery. P4 used an A100 with torch 2.7, this run Tesla T4s with torch 2.11.
- Without position, no head predicts a move above 0.03% of the shift. The limit was 1%.
- Every backbone gives the same features, bit for bit, after all conditions.

## Files

- `<model>.json`: all metrics with standard errors, paired losses, checks, usable readouts and the environment.
- `heads/<model>.npz`: the frozen heads. `load_heads("naver")` finds them here. Please score with these and don't retrain them, so that our numbers stay comparable.

```bash
cd project_code/src
python -m dense_prediction.tables ../../results/runs/oxford_pets/dense_prediction   # prints the tables above
```
