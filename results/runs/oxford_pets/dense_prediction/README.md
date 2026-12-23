# Dense prediction with frozen heads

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
- A drop means that the frozen head no longer finds the position. Heads trained and tested during recovery show what is still there:

| Model | mIoU | Tracking, rows | Tracking, columns |
| --- | --- | --- | --- |
| RoPE-B (naver) | 94.0 ± 0.2 | 85.5 ± 0.6 | 32.9 ± 0.3 |
| RoPE-S (naver) | 89.6 ± 0.2 | 75.9 ± 0.5 | 10.7 ± 0.2 |
| RoPE-B (reg1-gap) | 88.1 ± 0.3 | 92.7 ± 0.4 | 81.2 ± 0.5 |
| RoPE-B (DINOv3) | 97.4 ± 0.2 | 98.9 ± 0.3 | 95.4 ± 0.4 |

On naver ViT-B and ViT-S most of the column position does not come back, even for a new head. On reg1-gap and DINOv3 it does.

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
| RoPE-B (naver) | 0.50 ± 0.04 | 4.24 | 5.39 | 4.70 | -0.18 ± 0.03 (not usable) | 6.64 | 7.46 | 6.47 |
| RoPE-S (naver) | 0.17 ± 0.01 | 4.56 | 4.68 | 4.73 | -0.02 ± 0.01 (not usable) | 6.47 | 6.51 | 6.46 |
| RoPE-B (reg1-gap) | 0.54 ± 0.04 | 4.20 | 5.40 | 4.64 | -0.24 ± 0.04 (not usable) | 6.70 | 7.30 | 6.51 |
| RoPE-B (DINOv3) | 1.38 ± 0.07 | 3.36 | 9.70 | 4.54 | 1.75 ± 0.09 | 4.71 | 8.91 | 6.44 |
| RoPE+APE-B (naver) | 0.58 ± 0.04 | 4.16 | 5.07 | 4.62 | -0.24 ± 0.03 (not usable) | 6.70 | 7.08 | 6.50 |
| APE-B (supervised) | 0.18 ± 0.02 | 4.55 | 4.70 | 4.64 | -0.03 ± 0.01 (not usable) | 6.49 | 6.49 | 6.51 |
| APE-B (AugReg) | 0.25 ± 0.02 | 4.48 | 4.67 | 4.63 | -0.04 ± 0.01 (not usable) | 6.50 | 6.50 | 6.50 |
| APE-B (SAM) | 1.14 ± 0.05 | 3.60 | 5.22 | 4.56 | -0.19 ± 0.03 (not usable) | 6.64 | 6.90 | 6.49 |
| APE-B (DeiT-III) | 0.31 ± 0.02 | 4.42 | 4.71 | 4.71 | -0.02 ± 0.01 (not usable) | 6.48 | 6.51 | 6.46 |
| APE-B (DINO) | 1.10 ± 0.05 | 3.63 | 5.44 | 4.55 | -0.22 ± 0.04 (not usable) | 6.68 | 6.89 | 6.50 |

Box centre is a weak test of position on this data, because most pets sit near the middle of the image. On the columns, nine of the ten intact models do no better than always guessing the training median. On the rows, heads refitted without any position are only 0.1 to 1.2 points of the image height worse than the intact ones. Please use `placement` for claims about position.

## 448 px

The placement scene at 448 px is the 224 px one at twice the resolution. Each intact model is scored twice on the same features: with the frozen 224 heads, and with heads trained at 448 px. Tracking in %.

| Model | mIoU, 224 heads | mIoU, own heads | Rows, 224 heads | Rows, own heads | Columns, 224 heads | Columns, own heads |
| --- | --- | --- | --- | --- | --- | --- |
| RoPE-B (naver) | 91.7 ± 0.2 | 93.8 ± 0.2 | 31.9 ± 0.5 | 93.9 ± 0.3 | 26.7 ± 0.5 | 73.7 ± 0.4 |
| RoPE-S (naver) | 86.0 ± 0.2 | 89.4 ± 0.2 | 12.7 ± 0.6 | 89.0 ± 0.5 | 23.9 ± 1.2 | 56.0 ± 0.5 |
| RoPE-B (reg1-gap) | 91.5 ± 0.2 | 93.8 ± 0.2 | 21.8 ± 0.4 | 77.8 ± 0.3 | 28.1 ± 0.4 | 79.2 ± 0.4 |
| RoPE-B (DINOv3) | 98.6 ± 0.2 | 98.8 ± 0.2 | 104.6 ± 0.1 | 101.3 ± 0.1 | 119.4 ± 0.2 | 100.5 ± 0.2 |
| RoPE+APE-B (naver) | 92.6 ± 0.2 | 94.2 ± 0.2 | 88.1 ± 0.6 | 95.8 ± 0.3 | 8.2 ± 0.5 | 80.4 ± 0.4 |
| APE-B (supervised) | 95.1 ± 0.2 | 95.6 ± 0.2 | 62.3 ± 0.3 | 70.7 ± 0.3 | 39.5 ± 0.2 | 43.1 ± 0.2 |
| APE-B (AugReg) | 95.5 ± 0.2 | 95.8 ± 0.2 | 83.3 ± 0.4 | 82.6 ± 0.3 | 39.2 ± 0.2 | 39.0 ± 0.2 |
| APE-B (SAM) | 97.1 ± 0.2 | 97.3 ± 0.2 | 94.4 ± 0.2 | 94.1 ± 0.2 | 99.6 ± 0.2 | 90.8 ± 0.2 |
| APE-B (DeiT-III) | 92.5 ± 0.2 | 94.0 ± 0.2 | 105.6 ± 0.5 | 94.4 ± 0.4 | 64.6 ± 0.4 | 68.4 ± 0.4 |
| APE-B (DINO) | 97.6 ± 0.2 | 97.8 ± 0.2 | 106.8 ± 0.2 | 96.2 ± 0.2 | 108.1 ± 0.4 | 90.9 ± 0.3 |

The same for the heads that read the prefix token (CLS, or the register on reg1-gap):

| Model | Rows, 224 heads | Rows, own heads | Columns, 224 heads | Columns, own heads |
| --- | --- | --- | --- | --- |
| RoPE-B (naver) | 32.3 ± 0.6 | 84.9 ± 0.4 | -8.6 ± 0.4 | 57.8 ± 0.3 |
| RoPE-S (naver) | 5.0 ± 1.0 | 92.6 ± 0.4 | 19.6 ± 0.8 | 78.5 ± 0.4 |
| RoPE-B (reg1-gap) | 78.1 ± 0.3 | 101.2 ± 0.2 | 75.3 ± 0.4 | 98.2 ± 0.3 |
| RoPE-B (DINOv3) | 124.8 ± 0.4 | 93.8 ± 0.3 | 159.9 ± 0.6 | 92.3 ± 0.3 |
| RoPE+APE-B (naver) | 57.3 ± 0.7 | 94.6 ± 0.4 | 3.5 ± 0.4 | 59.8 ± 0.3 |
| APE-B (supervised) | 68.9 ± 0.3 | 71.2 ± 0.3 | 39.2 ± 0.2 | 40.9 ± 0.2 |
| APE-B (AugReg) | 49.6 ± 0.4 | 50.0 ± 0.4 | 17.9 ± 0.2 | 22.3 ± 0.2 |
| APE-B (SAM) | 65.1 ± 0.3 | 84.8 ± 0.4 | 34.6 ± 0.2 | 66.8 ± 0.3 |
| APE-B (DeiT-III) | 80.8 ± 0.6 | 66.9 ± 0.4 | 40.2 ± 0.4 | 34.5 ± 0.3 |
| APE-B (DINO) | 87.3 ± 0.3 | 88.0 ± 0.3 | 80.2 ± 0.3 | 81.4 ± 0.4 |

- **The 224 px position heads of naver ViT-B and ViT-S do not carry over to 448 px.** With the pooled head they keep 14 to 36% of their 224 px tracking, and their CLS heads fail as well. The five APE models keep at least 83% with the pooled head.
- reg1-gap depends on the readout. Its pooled head keeps 32 to 39%, its register head 77 to 80%. DINOv3 keeps tracking with both, and its CLS head overshoots. The RoPE+APE model keeps rows and loses columns.
- Pooled heads trained at 448 px follow the move on every model, so the features still hold the position in a form that the old head cannot read. ViT-S loses some columns even then.
- At 448 px scaling and encoding change together. The naver models count rotations in patches, while reg1-gap, DINOv3 and the interpolated APE tables stretch with the image. [Changing only the scaling](#rotation-scaling-inside-one-model) shows how much of the drop it explains.
- Segmentation hardly notices the change of size: the 224 heads are 0.1 to 3.4 mIoU below the ones trained at 448 px.

Recovery is weaker at 448 px (heads trained at 448 px):

| Model | Intact mIoU | Lost without position | Lost after recovery (off in 0-5) |
| --- | --- | --- | --- |
| RoPE-B (naver) | 93.75 | 16.48 ± 0.34 | 9.29 ± 0.30 |
| RoPE-S (naver) | 89.43 | 39.79 ± 0.35 | 27.84 ± 0.38 |
| RoPE-B (reg1-gap) | 93.80 | 58.71 ± 0.23 | 39.88 ± 0.41 |
| RoPE-B (DINOv3) | 98.80 | 56.41 ± 0.40 | 13.98 ± 0.45 |
| RoPE+APE-B (naver) | 94.17 | 38.05 ± 0.41 |  |
| APE-B (supervised) | 95.56 | 49.53 ± 0.36 |  |
| APE-B (AugReg) | 95.81 | 52.18 ± 0.36 |  |
| APE-B (SAM) | 97.26 | 27.19 ± 0.37 |  |
| APE-B (DeiT-III) | 93.99 | 56.19 ± 0.27 |  |
| APE-B (DINO) | 97.75 | 8.51 ± 0.22 |  |

| Model | Intact, rows | Intact, columns | Recovery, rows | Recovery, columns |
| --- | --- | --- | --- | --- |
| RoPE-B (naver) | 93.9 ± 0.3 | 73.7 ± 0.4 | 62.0 ± 0.5 | 40.8 ± 0.5 |
| RoPE-S (naver) | 89.0 ± 0.5 | 56.0 ± 0.5 | 70.5 ± 0.6 | 17.0 ± 0.5 |
| RoPE-B (reg1-gap) | 77.8 ± 0.3 | 79.2 ± 0.4 | 5.4 ± 0.4 | -2.9 ± 0.5 |
| RoPE-B (DINOv3) | 101.3 ± 0.1 | 100.5 ± 0.2 | 84.6 ± 0.4 | 58.8 ± 0.5 |
| RoPE+APE-B (naver) | 95.8 ± 0.3 | 80.4 ± 0.4 |  |  |
| APE-B (supervised) | 70.7 ± 0.3 | 43.1 ± 0.2 |  |  |
| APE-B (AugReg) | 82.6 ± 0.3 | 39.0 ± 0.2 |  |  |
| APE-B (SAM) | 94.1 ± 0.2 | 90.8 ± 0.2 |  |  |
| APE-B (DeiT-III) | 94.4 ± 0.4 | 68.4 ± 0.4 |  |  |
| APE-B (DINO) | 96.2 ± 0.2 | 90.9 ± 0.3 |  |  |

## Rotation scaling inside one model

At 448 px the naver models take 28 patch steps where they took 14 at 224 px. Here the same model gets half steps, so its positions cover the 224 px range again. reg1-gap already stretches with the image, so it gets the reverse: full patch steps. Weights, images and patches stay the same. The [design and the reading rule](../../../../project_code/src/dense_prediction/README.md#rotation-scaling-inside-one-model-fixed-on-23-december-2026-before-its-first-run) were fixed before the run. ViT-B's two old heads are the exception, because [PR 16](../rope_scale/README.md) had already scored them.

**On naver ViT-B and ViT-S, scaling explains a large part of the drop, but not all of it.** With half steps the frozen 224 head gets the rows back and falls short on the columns. A new head passes on both.

Tracking in %, rows / columns, for the pooled heads. "Needed" is two thirds of what the 224 head follows at 224 px.

| Model | Needed | 224 head, normal | 224 head, rescaled | 224 head, rows only | 224 head, columns only | New head, rescaled | 448 head, normal |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RoPE-B (naver) | 58.4 / 49.7 | 31.9 / 26.7 | 83.1 / 49.3 | 88.9 / 23.7 | 30.2 / 48.2 | 84.5 / 58.5 | 93.9 / 73.7 |
| RoPE-S (naver) | 62.6 / 52.0 | 12.7 / 23.9 | 74.4 / 37.7 | 78.1 / 24.8 | 14.6 / 34.7 | 81.4 / 57.7 | 89.0 / 56.0 |
| RoPE-B (reg1-gap) | 46.2 / 48.1 | 21.8 / 28.1 | -8.5 / -30.8 | -10.0 / 53.0 | 45.6 / -23.0 | 84.4 / 75.8 | 77.8 / 79.2 |

Distance to that line, paired by image:

| Model | 224 head, rows | 224 head, columns | New head, rows | New head, columns | Reading |
| --- | --- | --- | --- | --- | --- |
| RoPE-B (naver) | 24.70 ± 0.27 | -0.36 ± 0.30 | 26.16 ± 0.25 | 8.80 ± 0.30 | scaling is not the whole reason |
| RoPE-S (naver) | 11.79 ± 0.51 | -14.35 ± 0.54 | 18.86 ± 0.46 | 5.63 ± 0.48 | scaling is not the whole reason |
| RoPE-B (reg1-gap) | -54.67 ± 0.52 | -78.95 ± 0.66 | 38.21 ± 0.45 | 27.65 ± 0.57 | read on its own |

- **Columns are the open part.** ViT-B misses the line by 0.36 ± 0.30 points, which is a borderline miss. ViT-S misses it by 14.35 ± 0.54, so it carries the reading.
- **The new head passes, so the position is still there** in a linear form that the old head does not read. On ViT-B some of it is lost: the new head follows 15.2 ± 0.4 points less of a column move than the 448 head does on the normal model, and 9.3 ± 0.4 less of a row move.
- **Each axis mostly depends on its own scaling.** Half steps along the rows alone restore the rows, and half steps along the columns alone restore part of the columns.
- **reg1-gap needs its stretching.** With patch steps all its old heads fail, and most of them point the wrong way. New heads follow the move well, so the position moved to a form the old ones cannot read. Stretching is still not enough for its pooled 224 head, which stays under two thirds on the normal model. With patch steps on one axis alone, its 224 heads follow moves along the other axis better, which we cannot explain yet.

The heads that read the prefix token (CLS, or the register on reg1-gap):

| Model | Needed | 224 head, normal | 224 head, rescaled | 224 head, rows only | 224 head, columns only | New head, rescaled | 448 head, normal |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RoPE-B (naver) | 38.0 / 15.0 | 32.3 / -8.6 | 62.2 / 24.8 | 59.9 / -12.3 | 32.9 / 26.1 | 50.9 / 24.9 | 84.9 / 57.8 |
| RoPE-S (naver) | 50.7 / 44.2 | 5.0 / 19.6 | 66.7 / 30.7 | 75.3 / 43.2 | 16.8 / 34.5 | 66.6 / 36.8 | 92.6 / 78.5 |
| RoPE-B (reg1-gap) | 65.0 / 65.0 | 78.1 / 75.3 | -19.8 / -9.9 | -27.2 / 96.3 | 96.6 / -8.8 | 99.0 / 99.5 | 101.2 / 98.2 |

- ViT-S agrees on the old head: rows pass, columns miss. Its new CLS head misses the columns too, so by the rule the CLS reading stays open.
- ViT-B's old CLS head passes on both axes. Its columns say little, because that head followed only 22.5% of a column move at 224 px, below our 25% limit for a usable readout.

Half steps do not break the naver models:

| Model | mIoU, normal | mIoU, rescaled | Change | Lost after recovery, normal | Lost after recovery, rescaled | Top-1, normal | Change in top-1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RoPE-B (naver) | 93.75 | 94.89 | 1.14 ± 0.05 | 9.29 ± 0.30 | 5.45 ± 0.25 | 78.22 | -1.72 ± 0.43 |
| RoPE-S (naver) | 89.43 | 90.80 | 1.37 ± 0.06 | 27.84 ± 0.38 | 20.95 ± 0.37 | 71.58 | -0.48 ± 0.49 |
| RoPE-B (reg1-gap) | 93.80 | 91.18 | -2.62 ± 0.08 | 39.88 ± 0.41 | 39.73 ± 0.36 | 77.52 | 0.24 ± 0.43 |

- Segmentation gets better on both naver models, and less is lost after recovery. So part of the weaker recovery at 448 px comes from the scaling. reg1-gap loses mIoU with patch steps.
- Top-1 falls by 1.72 ± 0.43 points on ViT-B. On ViT-S and reg1-gap the change is within two standard errors. These are 5,000 ImageNet images upsampled from 256 px.

This is one task on three checkpoints. It says that the scaling decides much of what an old head can read at a new size. It does not say that half steps make the models better in general, and it leaves the columns unexplained.

## Checks

All 36 checks at 224 px, all 20 at 448 px and all 25 of the scaling runs pass.

- mIoU on naver ViT-B and ViT-S is within 0.03 points of the P4 runs, intact, without position and after recovery. P4 used an A100 with torch 2.7, this run Tesla T4s with torch 2.11.
- Without position, no head predicts a move above 0.03% of the shift at 224 px, or above 0.3% at 448 px. The limit was 1%.
- Every backbone gives the same features, bit for bit, after all conditions.
- In the scaling runs the normal arms repeat our earlier 224 and 448 px tracking to four decimals, and ViT-B matches PR 16 within 0.004 points on 16 values. The rescaled rotation tables equal the 224 px ones where the positions coincide.

## Files

- `<model>.json`: all metrics with standard errors, paired losses, checks, usable readouts and the environment.
- `<model>_448.json`: the same at 448 px, with the 224 heads under `heads_224`. `<model>_refit_from_6.json`: heads trained during recovery.
- `<model>_scaling_448.json`: every arm of the scaling runs with all three heads, margins and checks. `<model>_scaling_top1_448.json`: top-1, with one digit per image for right or wrong. The new heads are `heads/<model>_scaling_448.npz`.
- `heads/`: the frozen heads. `load_heads("naver")` and `load_heads("naver", 448)` find them here. `<model>_scenes.npz` are the [ADE20K](../../ade20k_val/dense_prediction/README.md) ones. Please score with these and don't retrain them, so that our numbers stay comparable.

```bash
cd project_code/src
python -m dense_prediction.tables ../../results/runs/oxford_pets/dense_prediction   # prints the tables above
```

`gain` is measured against the median box centre of the training images, the best constant guess under absolute error. It used the mean before, which changed no gain by more than 0.02 points and no usable flag.
