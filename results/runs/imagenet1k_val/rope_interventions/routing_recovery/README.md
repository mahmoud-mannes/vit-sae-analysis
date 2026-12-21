# Which part of attention brings performance back?

**Keeping RoPE only for how patches choose other patches brought ViT-B back to 65.48% top-1.** Keeping it only for the two CLS directions gave 27.91%. Ordinary recovery gave 64.43%. The classifier is the model's own, with unchanged weights.

We turned RoPE off in blocks 0–5. Every head in 6–8 got the same edit on both axes. Blocks 9–11 used ordinary RoPE. Think of a patch giving CLS 20% of its attention. **M** decides how to divide the remaining 80% among patches. **G** sets the 20% given to CLS. **R** decides what CLS reads. Each row lists exactly which decisions keep RoPE. The others use scores without rotation on the same input tokens. CLS stays present throughout.

| Arm | What keeps RoPE in 6–8 | B top-1 | S top-1 | B mIoU | S mIoU |
|---|---|---:|---:|---:|---:|
| MGR | All three (ordinary recovery) | 64.43 | 41.43 | 91.57 | 80.13 |
| M | Patch choice only | 65.48 | 49.15 | 92.08 | 83.10 |
| GR | Both CLS directions only | 27.91 | 14.65 | 73.56 | 67.21 |
| G | Patches reading CLS only | 27.54 | 14.65 | 73.68 | 67.08 |
| R | CLS reading patches only | 34.62 | 22.66 | 75.20 | 69.62 |
| MG | Patch choice and patches reading CLS | 64.38 | 41.55 | 91.58 | 80.05 |
| MR | Patch choice and CLS reading patches | 65.75 | 48.97 | 92.08 | 83.11 |
| OFF | None until block 9 | 34.40 | 22.75 | 75.25 | 69.52 |
| ALL-OFF | None anywhere, including 9–11 | 33.52 | 20.65 | 75.09 | 68.67 |

Top-1 uses 4,096 ImageNet repack images. The 3,669 Oxford-IIIT Pet images use one frozen binary segmentation head per model. With RoPE on throughout, mIoU was 93.00 / 89.09 for B / S. **Refitting the segmentation head with RoPE off everywhere** raised 75.09 / 68.67 to 90.97 / 86.00. A new foreground classifier can perform well even when a refitted location readout stays at chance on a translated image.

Extending the edit through block 11 left B at 27.93% top-1 with only the CLS directions rotated, below 33.52% with RoPE off everywhere. This makes a percentage attribution of total recovery misleading. In a separate 768-image test, a fixed distance and direction bias in patch choice restored 17.41 of 18.65 lost mIoU points on B and 14.02 of 13.62 on S. That test edited all blocks up to the location readout after block 10. The narrower 6–8 offset test remains open.

[All arms and matched controls](WINDOW.md) · [Refits and shuffle rules](BASELINES.md) · [Fixed offsets and CLS reference](FRAME.md) · [Raw table](window_check.csv) · [Reproduction](../../../../../project_code/src/experiments/rope/routing_recovery/README.md)

These are exploratory measurements with PyTorch 2.7.0 and cuDNN 9.8. The team's original 5,000-image classification protocol, shared dense suite and final environment checks are pending.

## Earlier six-head experiment and baseline sweep

**[Start with the unedited models](BASELINES.md).** We gave ViT-B the same 3,669 ordinary Oxford Pet images and scored them with the same frozen segmentation head. With RoPE on throughout it scored **93.00 mIoU**. With RoPE off throughout it scored **75.09**. Switching RoPE on at block 5 gave **94.34**, and switching it on at block 6 gave **91.57**. Blocks are numbered 0–11.

The original **2.71 points** compare two edits *within* the block 6 run. On the original 768 images, normal scored 93.24, all off 75.59 and the unedited block 6 run 91.98. Restoring how patches read other patches gave 91.97. Restoring how much each patch read from CLS gave 89.26. The gap from normal to unedited recovery was 1.27 points.

## What did we change?

**The direction was patch → CLS.** A patch is the query. The idea was that a patch might use the unrotated CLS token as a reference. That requires checking what the patch reads from CLS. Reversing the direction would change the update to CLS itself.

Each patch can read CLS and all 196 patches, including itself. There are two questions about its attention weights.

1. What fraction goes to CLS?
2. How does the patch split the rest among the 196 patches?

For each of the six heads, we calculate the attention scores twice from the **same incoming tokens**. The first calculation uses the usual RoPE. The second removes the row rotation from patch queries and the patch keys they read, keeping column rotation. We take one answer from each calculation because simply disabling row RoPE changes both at once.

Suppose a patch gives CLS 20% with row rotation and 5% without it. Imagine only two patch keys for the [illustrated example](attention_example.png). The numbers below illustrate the arithmetic.

| Calculation | CLS | Patch A | Patch B | Split between A and B |
|---|---:|---:|---:|---:|
| Usual attention at this head | 20% | 48% | 32% | 60 / 40 |
| Remove row rotation here | 5% | 28.5% | 66.5% | 30 / 70 |
| Restore patch choice (`m`) | 5% | 57% | 38% | 60 / 40 |
| Restore CLS weight (`cz`) | 20% | 24% | 56% | 30 / 70 |

We leave the CLS query's own attention row and all value vectors alone at this step. Later layers can change, including CLS. Each subsequent edit uses the tokens that actually reached that layer. We never copy activations from a separate clean image pass. A [separate shift control](#exploratory-checks) tested the reverse direction.

## Why these choices?

* **Block 6 and six heads.** [RB-7 part d](../rb7/rb7_report.md) already identified six heads per model by how much SSDC fell when each lost RoPE after the 0–5 window. This lets us ask whether the same heads help a task without choosing them on Pet scores. The [switch-point sweep](BASELINES.md) tests how much the choice of block matters.
* **Rows first.** Several strong heads in RB-7 favored the row axis. Keeping columns intact makes it possible to change one axis at a time. We repeated the comparison for columns below.
* **Why restore two terms for CLS?** The CLS weight depends on both the CLS score and the scores it competes with. In the code, `C` is the score for the CLS key and `Z` is the log of the sum of exponentiated patch scores. The CLS weight is `sigmoid(C − Z)`. Restoring C alone would still leave the competition changed. The [follow-up](FOLLOWUP.md) tests each term separately.
* **Why freeze the head?** The original test asks how well the same readout works when RoPE changes. The [additional fits](BASELINES.md) let each condition learn its own readout on the same training images.

In the original files `clean` means no local head edit and `none` means no local term restored. Both can have RoPE on in later blocks. Only `off` in the new baseline files turns RoPE off everywhere.

![Paired task comparisons, resolution sweep and shuffled-patch SSDC](results.png)

## Held-out tasks at 224

All columns below use RoPE starting at block 6. “Neither” is the second row of the example above. The images stay in their original order for both tasks. The shuffled images in the SSDC measurement below serve a different purpose.

| Task | Model | Unedited recovery | Neither | CLS weight | Patch mixing | Mixing minus CLS weight, 95% interval |
|---|---|---:|---:|---:|---:|---:|
| Pet mIoU | S | 81.27 | 73.50 | 74.44 | 80.60 | +6.16 [5.53, 6.79] |
| Pet mIoU | B | 91.98 | 89.55 | 89.26 | 91.97 | +2.71 [2.33, 3.13] |
| ImageNet top-1 | S | 44.34 | 30.47 | 31.35 | 43.85 | +12.50 [10.35, 14.84] |
| ImageNet top-1 | B | 65.92 | 60.16 | 59.28 | 65.23 | +5.96 [4.30, 7.71] |

The primary endpoint is an independent binary segmentation evaluation on 768 [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/) test images. A frozen ridge readout fitted on 1,536 intact trainval images uses normalized input features to block 11. The two-class mIoU pools foreground and background counts across valid pixels, ignoring unlabelled trimap regions. The secondary classification endpoint uses 1,024 validation images from the [ImageNet 256×256 repack](https://huggingface.co/datasets/benjamin-paine/imagenet-1k-256x256), rows 3512–4535. These results have different scope from a full segmentation benchmark or original ILSVRC validation.

With early RoPE intact the gap fell to 0.66 and 0.27 mIoU points on S and B. Three block-matched control groups averaged 2.43 and 0.40 points during recovery. The excess over those controls was 3.73 [3.15, 4.30] and 2.31 [1.97, 2.68]. Those three draws provide limited coverage of alternative heads. Column interventions gave recovery gaps of 4.43 and 1.76 mIoU points.

## Spatial similarity and performance can disagree

SSDC is the Spearman correlation of mean patch cosine similarity with negative Manhattan distance at the input to block 11. Compare arms within each row. The aggregate depends on image content and sample size.

| Images | S mixing | S CLS weight | B mixing | B CLS weight |
|---|---:|---:|---:|---:|
| 512 shuffled | 0.394 | 0.363 | 0.505 | 0.598 |
| 1,024 fresh shuffled | 0.473 | 0.436 | 0.617 | 0.670 |
| 768 unshuffled pets | 0.560 | 0.574 | 0.498 | 0.515 |
| 1,024 unshuffled ImageNet | 0.780 | 0.796 | 0.733 | 0.758 |

The first shuffled result prompted a [follow-up](../../../../../project_code/src/experiments/rope/routing_recovery/BRIDGE.md). The ordering repeated in each quarter of the fresh shuffled sample. On unshuffled inputs the SSDC calculation shared a forward pass with each task. Predicted classes and segmentation counts matched the original outputs exactly. ViT-S changed ordering between shuffled and natural images. Natural-image similarity can reflect semantics in addition to spatial layout.

## Exploratory checks

* **What matters within patch mixing?** With CLS weight held clean, restoring the attention mass at each exact patch distance gave 78.09 / 90.65 mIoU on S / B. Restoring the distribution within each distance instead gave 77.22 / 90.76. Both helped relative to leaving patch routing impaired. Choice within a distance combines content and direction.
* **Head interactions.** The search compared six individual heads, 15 pairs and six leave-one-out sets on 192 separate trainval images. For S, b6h0 and b7h4 together cost 5.49 mIoU points on the held-out set, 0.74 [0.55, 0.94] above the sum of individual losses. For B, b6h6 and b6h1 cost 1.45 together, 0.20 [0.15, 0.24] above the sum. Nonadditivity on mIoU can reflect the metric itself. It does not imply direct communication between heads.
* **Image edges.** We subtracted a centered estimate of the spatial pattern in the patch log partition Z and compared against a shuffled correction, keeping the grid intact. Recovery mIoU changed by −0.04 / −0.13 points. On 384 additional images we moved identical labelled pixels from inside to the edge. The change at the edge minus the change inside was −0.20 / −0.41 points for B with mean-color / reflection padding, compared with +0.04 / +0.16 for S. Context changes with padding, and changing Z is equivalent to the opposite CLS score shift at the gate.
* **Direct CLS reference.** Coherent virtual CLS shifts at one, two and four patch offsets lacked a consistent classification dose response relative to shuffled changes. On the additional unmodified pet images, ±2 row shifts versus shuffled changes gave −0.015 / −0.043 mIoU points during recovery.
* **Resolution.** On the same 256 images at 224, 320 and 448, the mIoU advantage for patch mixing was 5.77, 7.04 and 3.98 on S, versus 2.48, 5.33 and 7.68 on B. Both unedited recovery baselines deteriorated. Larger restoration gaps alone cannot establish improved extrapolation.

## Measurements

The intervals are paired, unadjusted percentile intervals over 4,000 whole-image resamples, conditional on the fitted readouts and checkpoints. The matched-content and same-input analyses followed earlier observations. A fresh process on the same GPU reproduced both readout fits and all 3,072 primary image-condition confusion arrays exactly.

* [paired.npz](paired.npz) contains only per-image measurements. Keys combine dataset, model, window and arm. Pet arrays have 768 rows with TN, FP, FN, TP counts. ImageNet arrays contain 1,024 correctness indicators. All arms use the same image order within each dataset. See the [CPU tests](../../../../../tests/test_rope_routing.py).
* [Segmentation](segmentation.csv) and [paired contrasts](dense_effects.csv) use mIoU points. Select region `all` and n=768 for the primary test, or n=256 across resolutions. Border means the outer 32 pixels. Near means within eight pixels of the unlabelled trimap band in either a horizontal, vertical or diagonal direction.
* [Classification](classification.csv) and [paired contrasts](classification_effects.csv) report accuracy and loss. Positive accuracy or negative-loss differences favor the first named arm. The difference window subtracts intact from recovery.
* [Head search](head_search.csv), [matched pixels](matched.csv), [CLS doses](dose.csv), [coordinate probes](probes.csv) and [directional profiles](profiles.csv) cover the exploratory controls.
* [Spatial similarity](spatial.csv) reports the shuffled sample and halves. [Same-input results](same_inputs.csv) include the fresh shuffled sample and task images, with each quarter recorded separately.
