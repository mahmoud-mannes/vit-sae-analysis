# Which part of attention brings segmentation back?

When the first six blocks lack RoPE, **the way patches choose other patches accounts for most of the recovery we can measure with the original segmentation head**. On ViT-B, removing the rotation used for that choice in blocks 6–8 took mIoU from 91.57 to 73.56. With all RoPE disabled the score was 75.09. On ViT-S the corresponding scores were 80.13, 67.21 and 68.67.

[Initial protocol](../../../../../project_code/src/experiments/rope/routing_recovery/WINDOW.md) · [Additional checks](../../../../../project_code/src/experiments/rope/routing_recovery/WINDOW_CHECK.md) · [Reproduction and evaluator adapter](../../../../../project_code/src/experiments/rope/routing_recovery/README.md) · [Earlier baselines](BASELINES.md)

## What changed?

Blocks are numbered from zero. We turned off RoPE in blocks 0–5, varied it in 6–8, and kept it on in 9–11. The [earlier sweep](BASELINES.md) motivated that choice. All layers still ran. Every head in the three middle blocks got the same edit on both axes.

Imagine a patch gives CLS 20% of its attention. We can separately change how it divides the other 80% among patches, the 20% it gives CLS, and how CLS itself reads the image. For each decision we can use attention scores computed with or without RoPE from the same incoming tokens. The patch-to-CLS weight uses the entire softmax denominator. Changes in that weight can come from patch scores even if the CLS score is unchanged. No attention link or token is removed. Later blocks receive the resulting activations.

![Frozen-head mIoU under all eight combinations of the three attention decisions](window.png)

| RoPE active in blocks 6–8 | B mIoU | S mIoU | B top-1 | S top-1 |
|---|---:|---:|---:|---:|
| All three | 91.57 | 80.13 | 64.43 | 41.43 |
| Patch choice only | 92.08 | 83.10 | 65.48 | 49.15 |
| Both CLS directions only | 73.56 | 67.21 | 27.91 | 14.65 |
| None | 75.25 | 69.52 | 34.40 | 22.75 |
| Patch choice and CLS query | 92.08 | 83.11 | 65.75 | 48.97 |
| Patch → CLS only | 73.68 | 67.08 | 27.54 | 14.65 |
| Patch choice and patch → CLS | 91.58 | 80.05 | 64.38 | 41.55 |
| CLS query only | 75.20 | 69.62 | 34.62 | 22.66 |

Top-1 is a percentage on 4,096 additional ImageNet repack rows. Those inputs were added after the first ViT-B results. The initial 1,024-image comparison is in [window_scores.csv](window_scores.csv). All mIoUs use the same 3,669 Oxford-IIIT Pet test images. Each model has one frozen binary readout trained with normal RoPE.

**The “None” row still has RoPE in blocks 9–11.** For both checkpoints, keeping RoPE only for the two CLS directions in 6–8 gave lower mIoU and top-1 than this row. Mixing attention weights from different calculations can push performance below the all-off baseline. It would be misleading to assign more than 100% of recovery to one component.

## Is this just damage from changing attention?

We also made the same change with normal early RoPE. Each loss is relative to the unedited model with the same early schedule. Brackets give 95% percentile intervals from 4,000 paired image resamples, conditional on the fitted models.

| mIoU loss when patch choice loses RoPE | ViT-B | ViT-S |
|---|---:|---:|
| During recovery | 18.01 [17.45, 18.61] | 12.92 [12.39, 13.45] |
| Early RoPE intact | 2.65 [2.51, 2.79] | 3.43 [3.28, 3.59] |
| Additional loss during recovery | 15.36 [14.79, 15.93] | 9.49 [8.95, 10.01] |

The larger effect after the early ablation ties the edit to recovery. It does not by itself identify how attention chooses useful patches, or prove an absolute coordinate system has been rebuilt.

**How much depends on the segmentation head?** Refitting an otherwise identical head for each condition reduced the loss to 2.76 [2.56, 2.98] on B and 3.15 [2.90, 3.40] on S. A new readout can still use much of the altered representation. These results concern the original head's ability to read the features. A foreground classifier can use image content at each grid slot without recovering absolute coordinates.

## Can later layers compensate?

After the first six ViT-B settings we extended each edit through block 11. Now the last row has no RoPE anywhere and the first row is ordinary recovery. Segmentation uses the normalized patch stream entering block 11. Classification includes block 11.

| RoPE active in blocks 6–11 | B mIoU | S mIoU | B top-1 | S top-1 |
|---|---:|---:|---:|---:|
| All three | 91.57 | 80.13 | 64.43 | 41.43 |
| Patch choice only | 92.12 | 83.06 | 65.09 | 48.78 |
| Both CLS directions only | 72.75 | 66.25 | 27.93 | 13.38 |
| None | 75.09 | 68.67 | 33.52 | 20.65 |

The split persists even when later blocks cannot reintroduce the missing rotations. Removing RoPE only from patch choice through block 11 cost 18.83 [18.24, 19.41] and 13.88 [13.32, 14.43] mIoU points on B and S. On the additional repack images it cost 36.50 [34.91, 38.06] and 28.05 [26.64, 29.57] percentage points of top-1 accuracy. CLS remains available throughout. This intervention tests the role of rotations in CLS interactions, not whether the model can dispense with CLS.

## Why the original six heads left so much performance intact

The [original experiment](README.md) removed only row rotation in patch-query interactions in six heads chosen by SSDC. Leaving column rotation and the other heads alone still gave **88.92** on B when neither term was restored. The comparison below removes both axes from patch choice while leaving both CLS directions on. The earlier six-head selection includes a block 9 head on S, so that row differs in coverage from the restricted rankings.

| Patch choice loses RoPE in | B mIoU | S mIoU |
|---|---:|---:|
| No edit | 91.57 | 80.13 |
| Original RB-7 six | 87.14 | 70.03 |
| One third by SSDC | 80.99 | 68.07 |
| One third by training mIoU | 75.31 | 61.29 |
| All heads in blocks 6–8 | 73.56 | 67.21 |

Within 6–8, one third means 12 of 36 heads on B and 6 of 18 on S. For the task ranking we measured each head's individual loss on the first 384 head-fitting images. The other ranking uses [RB-0](../rb0/w8_singles_ssdc.csv) cost_b11. The two rankings differ in metric, the intervention used to rank a head, and the number selected in each block. Both are independent of the Pet test labels.

Removing both axes from all three decisions in the original RB-7 six cost 10.55 and 18.16 points of top-1 on the 1,024-image subset. S lost more here too, but the unequal head fractions and different blocks complicate that comparison.

The task-selected groups lost 16.27 points on B and 18.84 on S. Eight random groups with the same head counts per block lost 6.41 and 4.23 points on average. On S, editing just the task-selected third hurt more than editing the whole window. Effects interact, so the selected losses cannot be added up or interpreted as shares of recovery.

## What did the position probes measure?

On both models, keeping RoPE only for the two CLS directions gave better row predictions than keeping patch choice alone. The ordering reversed on segmentation. The row probes were frozen after fitting on normal activations, and chance is 7.14%. Exact-position chance is 0.51%. Even the higher row scores are below 13%, so this is weak absolute decoding. SSDC here follows the team's batch-shared RB-0 shuffle. The probes use independent permutations as in the [baseline protocol](../../../../../project_code/src/experiments/rope/routing_recovery/ONSET.md).

### ViT-B

| RoPE in 6–8 | Frozen mIoU | Refit mIoU | SSDC | Exact position (%) | Row (%) | Column (%) |
|---|---:|---:|---:|---:|---:|---:|
| All three | 91.57 | 93.97 | 0.330 | 1.03 | 12.97 | 7.97 |
| Patch choice only | 92.08 | 94.04 | 0.379 | 0.58 | 7.97 | 7.50 |
| Both CLS directions only | 73.56 | 91.21 | 0.225 | 0.89 | 11.18 | 7.57 |
| None | 75.25 | 91.22 | 0.141 | 0.54 | 7.71 | 7.38 |

### ViT-S

| RoPE in 6–8 | Frozen mIoU | Refit mIoU | SSDC | Exact position (%) | Row (%) | Column (%) |
|---|---:|---:|---:|---:|---:|---:|
| All three | 80.13 | 89.57 | 0.244 | 0.86 | 11.33 | 8.25 |
| Patch choice only | 83.10 | 90.34 | 0.329 | 0.56 | 7.62 | 7.27 |
| Both CLS directions only | 67.21 | 86.41 | 0.125 | 0.82 | 10.66 | 8.04 |
| None | 69.52 | 86.45 | 0.141 | 0.57 | 7.53 | 7.26 |

## Scope and checks

- Two Naver checkpoints at 224. Binary Pets is a separate evaluator while the shared dense suite is pending. The test split has been used in prior work.
- The additional repack rows [16000, 20096) cover 989 classes and 4096 unique JPEGs, with one byte-for-byte match to an earlier experiment (rows 16351 and 13857). We retained the full set. Excluding the repeated image changed every score by less than 0.02 points and the patch-choice removal losses by less than 0.01 points. See [window_check.csv](window_check.csv).
- We repeated all eight short-window settings through the ordinary model forward pass. The cached and ordinary forward passes agreed on all 58,704 per-image segmentation confusion vectors. Shared schedules matched the [baseline arrays](onset_pairs.npz). The CPU tests also check the attention probabilities directly.
- [Condition scores](window_scores.csv) · [Paired effects](window_effects.csv) · [Additional checks](window_check.csv) · [Head ranking](window_ranking.csv) · [Head groups](window_groups.json) · [Per-image measurements](window_pairs.npz)

In the tables, `m` means patch choice keeps RoPE, `g` means the patch-to-CLS weight keeps it and `r` means the CLS query reads rotated patch keys. The letters always say what keeps RoPE. For example `gr` removes it only from patch choice. The label `off` applies only inside the named window.
