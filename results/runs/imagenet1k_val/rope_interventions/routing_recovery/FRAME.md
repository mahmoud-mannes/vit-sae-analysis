# What does RoPE recover about position?

**A fixed preference for relative patch offsets restored most of the segmentation gain.** On ViT-B, adding that preference raised frozen Pet segmentation from 73.37 to 90.77 mIoU. Ordinary recovery scored 92.02 on the same 768 images. ViT-S went from 66.49 to 80.51, against 80.11 for ordinary recovery.

**Two location readouts followed different cues.** When the image moved right and the CLS phase suggested it moved left, for example, we could measure which cue each prediction followed. Averaging across both axes, the mean of the patch tokens followed the real movement. The CLS token followed the conflicting reference. The split survived training new readouts on recovery features. Neither readout reproduced the full distance.

These results show what the interventions change in two Naver checkpoints at 224 pixels. They leave open whether the model needs absolute coordinates to segment a pet.

## What exactly changed?

In [ordinary recovery](WINDOW.md), RoPE is off in blocks 0–5 and comes back in block 6. We intervened on both axes of every head. We took all measurements at the normalized input to block 11, so the last attention operation measured is in block 10. The short window edits 6–8 and leaves 9–10 on. The full window edits 6–10. The intact baseline uses RoPE throughout.

For each patch, separate three decisions.

- **M** determines how the patch divides its attention among other patch tokens, including itself, conditional on reading a patch.
- **G** determines how much attention the patch gives CLS. This weight is sigmoid(C − Z), where C is its score for CLS and Z is the log of the sum of exponentiated patch scores. Changing patch scores can change the weight even when C stays fixed.
- **R** determines what CLS reads from the patches. This is the reverse direction.

A letter means that decision uses rotated scores. An omitted decision uses unrotated scores computed on the same incoming tokens. We keep CLS and the value vectors available throughout. We tested all eight combinations in each window. The two windows share ordinary recovery (`full_mgr`). For example, `full_gr` removes the effect of rotation on patch choice alone. The [segmentation table](frame_seg.csv) and [translation table](frame_tiles.csv) include every combination.

## Which part of patch choice helps segmentation?

For each layer and head, we estimated a fixed score change from the mean patch queries and keys of 512 training images. We grouped pairs of patches with the same squared distance. **D** is the average change in each group. **A** is the remaining fixed preference for direction at that distance. **X** is the difference between the actual RoPE score change for the incoming tokens and D + A. All conditions retain the unrotated content scores. G and R still use RoPE in this table.

| Added to patch choice | ViT-B mIoU | ViT-S mIoU |
|---|---:|---:|
| Nothing | 73.37 | 66.49 |
| Distance D | 83.22 | 71.72 |
| Direction A | 83.63 | 74.26 |
| Input-dependent residual X | 77.39 | 61.97 |
| D + X | 85.54 | 70.80 |
| A + X | 87.92 | 70.74 |
| D + A | **90.77** | **80.51** |
| D + A + X (ordinary recovery) | 92.02 | 80.11 |

Adding D + A gained **17.41** points [16.23, 18.60] on B and **14.02** [12.86, 15.22] on S. Adding X last gained 1.25 [0.91, 1.59] on B and −0.40 [−0.89, 0.08] on S. Across all six orders of addition, the mean contributions of D, A and X were 7.20, 8.60 and 2.86 points on B and 7.38, 8.62 and −2.38 on S. These contributions depend on the chosen decomposition.

In a stricter check, we used D + A for patch choice and left both G and R unrotated (`fixed_only`). This gave **91.10 / 81.63** mIoU on B / S. In the separate translation task below, frozen pooled side accuracy was just **51.46% / 50.07%** under that edit. Good mask scores can coexist with poor transfer of an intact location readout. The same subset scored 93.30 / 89.47 intact and 75.58 / 67.94 with RoPE off. The [earlier 75.09 on B](BASELINES.md) used all 3,669 test images.

## Does the model know where the image is?

Move an 8 × 8 patch thumbnail from two patches left of center to two right, or from two above to two below. Each pair contains the same 196 patches on a 14 × 14 canvas. We never wrap or crop the thumbnail. A linear readout sees only the mean of the patch tokens or CLS, without patch indices.

A prediction can move from 0.60 to 0.62. It gets the **direction** right, covers just 7% of the four-patch **distance**, and gets one of the two **sides** right because both predictions lie above 0.5. Below, movement is signed and side accuracy uses the fixed midpoint.

| Recovery with intact readout | Vertical direction | Vertical movement | Vertical side | Horizontal direction | Horizontal movement | Horizontal side |
|---|---:|---:|---:|---:|---:|---:|
| B, patch mean | 99.61% | 29.28% | 56.05% | 67.32% | 2.42% | 50.13% |
| S, patch mean | 98.57% | 22.03% | 51.17% | 50.39% | −0.34% | 50.39% |

Across axes, frozen mean-patch predictions had absolute errors of **2.18 / 2.66 patches** on B / S, compared with 2 for always predicting the center and 1.10 / 0.75 for the intact model. Frozen CLS errors were 1.97 / 2.11 during recovery. Fitting only a slope and intercept on development images improved vertical side accuracy to 73.18% / 65.69% for the patch mean.

### Can a new readout use the recovered features?

In an exploratory [refit](frame_refit.csv), we trained a new linear readout on ordinary recovery, with the same 768 training images and 192 development images. The backbone stayed frozen. We trained at ±2 patches and tested additional distances on the first 384 test images without further fitting.

| Refit on recovery, patch mean | Vertical side at ±2 | Horizontal side at ±2 | Error at ±1 | Error at ±2 | Error at ±3 |
|---|---:|---:|---:|---:|---:|
| ViT-B | 96.74% | 71.42% | 0.76 | 1.43 | 2.21 |
| ViT-S | 94.79% | 63.02% | 0.81 | 1.39 | 2.03 |
| Always predict center | 50% | 50% | 1.00 | 2.00 | 3.00 |

Errors are in patches, averaged across axes. With RoPE off throughout, even a refit predicted zero movement and got 50% side accuracy. The refit shows that some position information remains accessible. It cannot tell us whether the original task head uses it.

## Is the reference the image boundary or CLS?

First we moved the same thumbnail within the finite grid, either one patch from center or three patches from center, flush with the edge. We then changed only the phase assigned to CLS. For a real offset d, shifting CLS by d keeps the thumbnail centered relative to CLS. Shifting by 2d puts the thumbnail on the opposite side relative to CLS. For a virtual move alone we kept the thumbnail centered and shifted CLS by −d. The background also changes its relation to CLS.

The first 384 images gave these frozen predictions. Each cell shows the patch mean / CLS displacement as a percentage of the actual move, averaged across axes. Virtual moves use the same denominator.

| Model, background, offset | Ordinary | Centered relative to CLS | Virtual move alone | Opposing reference |
|---|---:|---:|---:|---:|
| B, neutral, ±1 | 15.76 / 14.10 | 13.22 / 3.35 | 2.23 / 10.66 | 10.90 / −7.23 |
| B, neutral, ±3 | 14.64 / 11.89 | 12.18 / 2.55 | 1.33 / 8.57 | 11.93 / −6.63 |
| B, mean color, ±3 | 13.25 / 12.39 | 10.97 / 3.22 | 1.24 / 8.24 | 10.85 / −6.04 |
| S, neutral, ±1 | 10.94 / 15.94 | 7.53 / 2.88 | 3.13 / 13.05 | 4.08 / −9.69 |
| S, neutral, ±3 | 10.38 / 13.67 | 7.60 / 3.24 | 2.41 / 10.64 | 5.20 / −6.98 |
| S, mean color, ±3 | 10.20 / 13.60 | 6.86 / 3.18 | 2.94 / 10.51 | 3.87 / −7.05 |

On the neutral edge test, rotating only patch-to-patch scores (M and Z) retained 10.60% / 6.04% movement in the patch mean for B / S. Rotating only direct CLS interactions (C and R) retained 1.97% / −0.16%. In the CLS readout these two conditions gave 1.92% / 0.36% and 8.68% / 10.75%, respectively. This supports sensitivity to the finite patch layout even with no direct CLS phase. The response also appears in the interior. The comparison cannot isolate a particular boundary computation.

For pooled predictions, ordinary movement exceeded the sum of the centered and virtual responses by 1.14 [0.98, 1.29] percentage points on B and 0.38 [0.11, 0.65] on S. The corresponding CLS differences were 0.77 and −0.21. Evidence for interaction varies by readout. Moving **all** token phases together changed predictions by at most 0.00000114 in normalized units. See [all backgrounds, distances and axes](frame_edge.csv).

## Which direction of attention causes the reversal?

We fixed the comparison after the first half and tested it on the **other 384 images**. These images had already appeared at ±2, but this was their first opposing-reference test. We moved the thumbnail edge to edge at ±3. We applied the opposing phase to patch queries reading CLS, to the CLS query reading patches, or to both. The CLS self-score stays unchanged. Later layers can propagate the effects of either edit.

![Predicted displacement in each direction of attention on ViT-B and ViT-S](frame.png)

On B, shifting only **CLS reading patches** reversed the frozen CLS prediction to −5.20% [−5.66, −4.74]. Shifting only **patches reading CLS** left it positive at +10.25%. On S, the first edit brought it to +0.07% [−0.44, +0.59] and the second to +5.72%. Only the joint edit produced a clear reversal on S. This differs from the original [patch-to-CLS weight intervention](README.md), which changed only G.

| Both directions shifted | Patch mean, 95% interval | CLS, 95% interval | Vertical mean / CLS | Horizontal mean / CLS |
|---|---:|---:|---:|---:|
| B, frozen | +12.68 [12.05, 13.33] | −6.35 [−6.84, −5.84] | +24.19 / −10.52 | +1.17 / −2.17 |
| S, frozen | +4.64 [3.72, 5.60] | −6.69 [−7.31, −6.02] | +8.87 / −11.17 | +0.40 / −2.20 |
| B, refit | +23.41 [22.77, 24.09] | −2.25 [−2.35, −2.16] | +40.83 / −3.63 | +5.99 / −0.88 |
| S, refit | +26.78 [26.04, 27.54] | −10.62 [−11.07, −10.17] | +46.85 / −17.35 | +6.71 / −3.88 |

These are percentages of the real six-patch move. The vertical axis contributes most. The frozen S horizontal patch interval includes zero [−0.52, 1.40]. The same recovery-trained head was held fixed across all four shifts. The [paired results](frame_conflict.csv) include the interaction (both − query − key + neither), which was +0.99 / +0.87 points for frozen CLS and +0.08 / −0.04 for the frozen patch mean.

## Natural images and scope

On 765 images with foreground, we also predicted the midpoint of the tight box around foreground mask pixels. Mean absolute error across axes was 5.48% of image extent for the training-mean baseline. The intact pooled head gave 5.33% / 5.38% on B / S. Recovery gave 5.64% / 5.43% using the patch mean and 5.47% / 5.44% using CLS. For mask centroids, the baseline was 6.75%, recovery gave 6.70% / 6.60% pooled and 6.51% / 7.02% from CLS. The differences are small and mixed. These [mask-derived targets](frame_natural.csv) are a local proxy pending the shared dense suite.

## Reproduction and uncertainty

- The test set is positions 2688–3455 in the seeded Oxford-IIIT Pet test permutation. These images were new for translation and previously used for segmentation. We reproduced the old 768-image translation predictions exactly for intact, all-off and recovery. We used existing intact-trained segmentation heads on natural images and separate position readouts for translations, centroids and box centers.
- [Paired effects](frame_effects.csv) use 4,000 image bootstrap resamples. We average axes within each image for combined location metrics and recompute mIoU from aggregate counts. Intervals are descriptive, conditional on fitted heads, without adjustment for multiple comparisons. Direction ties below 0.0001 in normalized units get half credit.
- The [initial design](../../../../../project_code/src/experiments/rope/routing_recovery/FRAME.md) preceded scoring. The [refit](../../../../../project_code/src/experiments/rope/routing_recovery/FRAME_REFIT.md) and [second-half comparison](../../../../../project_code/src/experiments/rope/routing_recovery/FRAME_CONFLICT.md) were follow-ups. The reconstructed D + A + X readout differed from ordinary recovery by less than 0.000001 in relative norm in the numerical check.
- [Rebuild the seven tables and figure](../../../../../project_code/src/experiments/rope/routing_recovery/README.md) from the [paired arrays](frame_pairs.npz) on CPU, or replay the four stages on a GPU.
