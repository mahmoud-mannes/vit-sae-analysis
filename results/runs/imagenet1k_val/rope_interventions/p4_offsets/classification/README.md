# ImageNet top-1 on the original RB-0 validation slice

**All three models passed.** In each model, a fixed signed offset bias added to content scores recovered more than two thirds of the loss caused by removing rotation from patch selection. The gain exceeded three paired standard errors against scrambled distances and reversed signs separately. We used the [decision rule](../../../../../../project_code/src/experiments/rope/p4_offsets/PAPER.md) fixed before the A100 runs.

![Classification on all three models](top1.png)

## What the model could do with the tables

The table below reports top-1 on 5,000 ordered validation images at 224 px. Ordinary recovery starts RoPE at block 6. The main edits change patch choice in all heads of blocks 6–8. Patch attention to the prefix and the prefix's own attention use the original calculation on the incoming activations. The [main report](../README.md) gives the exact intervention and independent spatial measurements.

| ImageNet top-1 (%) | ViT-B | ViT-S | Reg1-gap |
|---|---:|---:|---:|
| Intact model | 84.64 | 81.36 | 83.88 |
| RoPE off throughout | 38.84 | 24.06 | 29.50 |
| Ordinary recovery | 70.52 | 48.60 | 56.28 |
| No offsets | 35.10 | 19.78 | 23.76 |
| Row only | 51.50 | 33.78 | 38.36 |
| Column only | 45.48 | 23.68 | 31.46 |
| Both signed axes | 65.82 | 44.56 | 53.92 |
| Scrambled distances | 48.10 | 30.52 | 37.72 |
| Signs reversed | 46.08 | 31.42 | 34.02 |
| Symmetric offsets | 56.36 | 38.68 | 43.50 |
| No offsets, blocks 6–11 | 34.72 | 18.30 | 23.50 |
| Both signed axes, blocks 6–11 | 64.98 | 43.46 | 54.38 |
| Intact fit, blocks 0–11 | 82.06 | 77.44 | 81.58 |

Extending the edits through block 11 left the signed scores within 1.10 points of the shorter edit in every model. Classification reads after the last block. In a separate control we fit new tables with RoPE active throughout and replaced patch choice in all twelve blocks. The cost relative to the intact model ranged from 2.30 to 3.92 points. Image-dependent unrotated content scores remained available in every edited head.

A [matched control in all twelve blocks](intact/README.md) removed the offsets while keeping both prefix interactions active. Top-1 fell to 39.46% on ViT-B, 22.30% on ViT-S and 30.94% on reg1-gap. The intact-fit tables restored 94.29%, 93.36% and 95.66% of that loss, respectively.

## How much of the loss came back?

| Paired gain (points) | ViT-B | ViT-S | Reg1-gap |
|---|---:|---:|---:|
| Ordinary recovery over all-off | 31.68 [30.26, 33.04] | 24.54 [23.24, 25.88] | 26.78 [25.36, 28.12] |
| Ordinary recovery over no offsets | 35.42 [34.02, 36.80] | 28.82 [27.48, 30.18] | 32.52 [31.18, 33.84] |
| Signed over no offsets | 30.72 [29.40, 32.02] | 24.78 [23.46, 26.08] | 30.16 [28.86, 31.48] |
| Ordinary recovery over signed | 4.70 [3.94, 5.44] | 4.04 [3.20, 4.88] | 2.36 [1.48, 3.24] |
| Signed over no offsets through block 11 | 30.26 [28.98, 31.58] | 25.16 [23.86, 26.46] | 30.88 [29.58, 32.18] |
| Intact model over intact fit | 2.58 [1.90, 3.26] | 3.92 [3.14, 4.74] | 2.30 [1.66, 2.94] |
| Fraction of patch-choice loss restored | 86.7% | 86.0% | 92.7% |
| Signed over all-off | 26.98 | 20.50 | 24.42 |

Intervals are paired 95% percentile intervals from 4,000 image bootstrap draws. The fraction divides the signed gain over no offsets by the ordinary recovery advantage over no offsets. Each model has its own denominator. The gain over the all-off model is listed separately. All quantities except fractions are top-1 percentage points.

## Distance and direction controls

| Signed gain in points (paired SE) | ViT-B | ViT-S | Reg1-gap |
|---|---:|---:|---:|
| Scrambled | 17.72 (0.57) | 14.04 (0.55) | 16.20 (0.56) |
| Flipped | 19.74 (0.60) | 13.14 (0.54) | 19.90 (0.60) |
| Symmetric | 9.46 (0.45) | 5.88 (0.40) | 10.42 (0.47) |

The paired SE is the sample standard deviation of per-image correctness differences divided by the square root of 5,000, converted to points. The symmetric comparison diagnoses direction separately from the two required controls. A symmetric bias can retain distinct horizontal and vertical distance preferences.

## Are the effects concentrated in previously identified heads?

For each model, removing offsets in the top third of ranked heads cost more than any of the eight random groups matched by block. The ranked loss exceeded the mean random loss by **12.36, 15.97 and 14.87 points** on B, S and reg1-gap. The tables also helped random heads, so the results support concentration of the effect while leaving a role for other heads.

We ranked the RB-0 single-head losses on one half of the 5,000 images and edited the top third on the other half. We swapped halves and combined held-out predictions in the original order. Each fold selected 12 heads on B and reg1-gap, and 6 on S. Eight random draws per fold matched the number of selected heads in every block.

| Held-out head groups | ViT-B | ViT-S | Reg1-gap |
|---|---:|---:|---:|
| Ranked loss | 26.80 [25.44, 28.12] | 26.78 [25.46, 28.04] | 27.98 [26.74, 29.22] |
| Ranked gain from signed offsets | 23.12 [21.82, 24.40] | 22.48 [21.24, 23.70] | 24.54 [23.34, 25.74] |
| Mean random loss | 14.44 [13.48, 15.37] | 10.80 [10.02, 11.61] | 13.11 [12.26, 13.96] |
| Mean random gain from signed offsets | 12.35 [11.51, 13.16] | 9.43 [8.80, 10.09] | 12.65 [11.91, 13.39] |
| Ranked loss minus mean random loss | 12.36 [11.48, 13.21] | 15.97 [15.09, 16.87] | 14.87 [13.96, 15.75] |
| Range of eight random losses | 10.64 to 17.08 | 3.62 to 16.98 | 9.74 to 18.46 |
| Ranked loss restored | 86.3% | 83.9% | 87.7% |

Loss is ordinary recovery minus the score with no offsets in just the chosen heads. Gain measures the increase when those same heads receive the signed tables. The random comparison averages correctness within each image before bootstrapping. The intervals condition on the fitted tables, the two selections and random draws. They do not cover head ranking or model training uncertainty.

## Reproduction checks

| Verification | ViT-B | ViT-S | Reg1-gap |
|---|---:|---:|---:|
| baseline mismatches | 0 | 0 | 0 |
| floor mismatches | 0 | 0 | 0 |
| window mismatches | 0 | 0 | 0 |
| Largest absolute batch SSDC difference | 3.99e-07 | 1.13e-06 | 3.03e-07 |

The mismatches compare per-image correctness against RB-0 on the H100. All 45,000 indicators matched. The largest absolute batch-shuffled SSDC discrepancy across all nine anchors was below 0.000002. The official validation and separate spatial samples have independent input hashes. We verified every classification run's two table fits against the separate spatial run and compared all 39 conditions under both shuffle rules.

[All top-1 scores](top1.csv) · [Paired effects](contrasts.csv) · [Discordant image counts and SEs](controls.csv) · [Decision](verdict.json) · [Correctness arrays](top1.npz) · [Replay instructions](../../../../../../project_code/src/experiments/rope/p4_offsets/README.md)

Each model directory contains its source, input and environment manifest, original baseline checks, selected heads by held-out fold and summary. All three models share the held_out_fold vector in top1.npz. The top-1 NPZ has one 31 × 5,000 matrix per model. The first 13 rows hold the full-model conditions. The rest hold the two interventions for each of nine held-out groups. The `arms` array records row order.
