# Does segmentation recover when RoPE comes back?

**[Follow-up on blocks 6–8](WINDOW.md)** separates the effect of RoPE on patch choice from its effects on the weight given to CLS and on the CLS query itself.

[How the six-head edits work](README.md#what-did-we-change) · [Fixed-offset experiment](FOLLOWUP.md) · [Replay the baselines](../../../../../project_code/src/experiments/rope/routing_recovery/README.md)

**Yes, with the original segmentation head.** Turning RoPE back on at block 6 closed **92%** of the all-off to normal gap on ViT-B and **56%** on ViT-S. The same patch features can also support a different head. On ViT-B, fitting the head on all-off features raised the all-off score from 75.09 to 90.97. That changes how we should interpret the size of the drop.

## First, leave the six heads alone

Every row uses the same 3,669 unshuffled Oxford-IIIT Pet test images and the same frozen binary head per checkpoint. All 12 blocks run. We change only where they get RoPE, in every head and on both axes. Block numbers start at zero.

| Where RoPE is active | ViT-B mIoU | ViT-S mIoU | What this tests |
|---|---:|---:|---|
| 0–11 | 93.00 | 89.09 | Normal model |
| Nowhere | 75.09 | 68.67 | All rotations disabled |
| 5–11 | 94.34 | 86.43 | Switch on at block 5 |
| 6–11 | 91.57 | 80.13 | Original recovery experiment |
| 4–11 | 94.94 | 91.50 | Switch on at the fifth block |

Turning RoPE back on at 6 gained **16.48 [15.88, 17.08]** points on B relative to all off. The recovery fraction is (91.57 − 75.09) / (93.00 − 75.09). Using unrounded scores and paired resampling gave **92.0% [90.7, 93.3]** on B and **56.1% [54.0, 58.2]** on S.

Starting at 5 beat normal on B by 1.34 points [1.20, 1.48] and fell short on S by 2.65 [2.29, 3.03]. On the 1,024-image classification subset B fell from 81.64% to 77.73% and S from 79.20% to 58.79%. A higher Pet score here does not justify changing the model's normal inference settings.

![Segmentation and SSDC at each RoPE switch point, with the two requested settings highlighted](onset.png)

### Why does one block matter so much?

Starting at 5 and starting at 6 differ only in whether block 5 gets RoPE. After seeing that difference we tried [disabling block 5 alone](../../../../../project_code/src/experiments/rope/routing_recovery/ONSET_CONTROL.md). This completed four combinations with blocks 6–11 always on.

| Effect of giving block 5 RoPE | ViT-B mIoU change | ViT-S mIoU change |
|---|---:|---:|
| With RoPE off in 0–4 | +2.77 | +6.31 |
| With RoPE on in 0–4 | −0.22 | +0.33 |
| Difference between those effects | +2.99 [2.78, 3.21] | +5.97 [5.64, 6.30] |

Block 5 helped much more when it was the first block to get RoPE. This exploratory check cannot tell us whether block 5 is unique.

## How closely does SSDC track the task?

SSDC asks whether nearby patches have more similar features than distant ones. We measure it on shuffled inputs to reduce the contribution of natural image content. Segmentation always uses ordinary images. Each point in the comparison is **one setting of a checkpoint**, with one aggregate SSDC and one aggregate mIoU. There is no per-image correlation between the two datasets.

**Rank correlation with frozen-head mIoU.** The first two score columns use the team's RB-0 shuffle. The last two use the 1,024 independent shuffles in the plot.

| Settings compared | Count | B, RB-0 | S, RB-0 | B, independent | S, independent |
|---|---:|---:|---:|---:|---:|
| All distinct switch points at the readout | 12 | 0.80 | 0.96 | 0.82 | 0.90 |
| Without normal and all off | 10 | 0.77 | 0.95 | 0.75 | 0.93 |
| Five consecutive active blocks, moving their location | 7 | 0.68 | 0.96 | 0.54 | 0.79 |

The first two rows vary both timing and the number of active blocks. In the last row we move a five-block window from blocks 0–4 through 6–10. Block 11 stays on. We read the normalized patch stream entering block 11, so a first switch at 11 is identical to all off for this readout. We verified that equality and counted it once. These settings overlap. The correlations describe the sweep and cannot identify a causal role for SSDC.

For example, B had similar SSDC on the 1,024 independent shuffles when starting at 6 or 7 (0.692 and 0.697) but lost 6.97 mIoU points [6.65, 7.30] when the switch moved to 7. The SSDC order reversed in the four smaller groups of 256 images. Similar aggregate scores can accompany different task performance.

### Why the shuffle rule matters

The first sweep gave higher normalized SSDC recovery than the repository. We therefore [repeated the measurement](../../../../../project_code/src/experiments/rope/routing_recovery/ONSET_SHUFFLE.md) on **exactly the same 1,000 images** under two shuffle rules. RB-0 shares one permutation within a batch, giving four permutations across 1,000 images. The second rule gives each image its own permutation. The metric ranks pairwise similarities after averaging them across images.

| Model and shuffle rule | Normal SSDC | All off | From 5 | From 6 | From 6, normalized | Range over 4 seeds |
|---|---:|---:|---:|---:|---:|---:|
| B, per batch | 0.455 | 0.022 | 0.377 | 0.330 | 71.0% | 68.3–71.2% |
| B, per image | 0.704 | 0.017 | 0.724 | 0.693 | 98.3% | 97.1–99.0% |
| S, per batch | 0.409 | 0.015 | 0.364 | 0.244 | 58.2% | 58.2–66.0% |
| S, per image | 0.614 | −0.001 | 0.698 | 0.565 | 92.1% | 89.5–92.1% |

The first five numeric columns use seed 20260908. Normalization uses (from 6 − off) / (normal − off). The ranges are the minima and maxima across four shuffle seeds. All six reference scores for normal, off and from 6 matched [RB-0 B](../rb0/w8_partA_naver.json) and [RB-0 S](../rb0/w8_partA_small.json) within 0.000002. Use the batch rule for direct comparisons with RB-0.

The score changes even though the model and all segmentation predictions stay fixed. A 98% SSDC recovery ratio is therefore specific to a measurement procedure. On these same 1,000 images the ViT-B six-head comparison still favored restoring the CLS weight for SSDC under both rules, while restoring patch choice helped the task more.

## What was the two-point gap?

The original comparison starts with RoPE back on at block 6. It then changes how the six RB-7 heads read from other tokens. **Patch → CLS** means the patch is the query. [The worked example](README.md#what-did-we-change) shows exactly which percentages change.

| ViT-B image set | Normal | All off | From 6 | Restore patch choice | Restore CLS weight | Difference between edits |
|---|---:|---:|---:|---:|---:|---:|
| Original 768 | 93.24 | 75.59 | 91.98 | 91.97 | 89.26 | +2.71 |
| Later 768 used for the offset test | 92.36 | 74.49 | 90.86 | 90.88 | 87.88 | +3.00 |
| Remaining 981 | 93.31 | 75.57 | 91.96 | 91.94 | 88.93 | +3.01 |
| All 3,669 | 93.00 | 75.09 | 91.57 | 91.53 | 88.65 | +2.89 |

All differences use unrounded scores. The 981 images had not appeared in earlier routing experiments. On them the paired gap was +3.01 [2.65, 3.36] on B and +6.21 [5.65, 6.81] on S. Across the entire test set the gaps were +2.89 [2.71, 3.08] and +6.23 [5.94, 6.52]. With early RoPE intact, the corresponding gaps were +0.28 and +0.64. The full test set includes all earlier samples.

The **+2.42** in the [offset test](FOLLOWUP.md) answers another question. On the later 768, the row edit with neither component restored scored 88.20. Adding only a fixed preference for signed row offsets to the patch weights raised that to 90.61.

## How much depends on the segmentation head?

The frozen head asks whether a readout trained on ordinary features still works. In a second pass we [refit the same kind of linear head](../../../../../project_code/src/experiments/rope/routing_recovery/ONSET_CONTROL.md) on each condition's features. The training images, labels and penalty stayed the same. This asks how much a new linear readout can use.

| Condition | B frozen | B refit | S frozen | S refit |
|---|---:|---:|---:|---:|
| Normal | 93.00 | 93.00 | 89.09 | 89.09 |
| All off | 75.09 | 90.97 | 68.67 | 86.00 |
| From 5 | 94.34 | 94.75 | 86.43 | 90.82 |
| From 6 | 91.57 | 93.97 | 80.13 | 89.57 |
| From 6, restore patch choice | 91.53 | 93.86 | 79.40 | 89.46 |
| From 6, restore CLS weight | 88.65 | 93.52 | 73.17 | 88.40 |

After refitting, patch choice still led by **0.34 [0.28, 0.41]** on B and **1.06 [0.93, 1.19]** on S. Refitting reduced the gap by 2.54 [2.37, 2.73] and 5.17 [4.88, 5.47] points respectively. Most of the original difference concerns how well the existing segmentation head can use the altered features. Neither comparison measures the total information in the backbone.

**Would changing just one number help?** We kept the original weights and [chose a single foreground cutoff](../../../../../project_code/src/experiments/rope/routing_recovery/ONSET_THRESHOLD.md) per condition using only the 1,536 training images. On the test set, the all-off scores rose to 83.38 on B and 74.60 on S. The gap between the two edits fell to 1.15 and 3.66 points. Changing the threshold alone accounts for some of the difference. Fitting a new weight vector reduced the gap further.

## Evaluation details

* The [main protocol](../../../../../project_code/src/experiments/rope/routing_recovery/ONSET.md) uses Naver ViT-B/16 and ViT-S/16 at 224 pixels. We fit one ridge readout per normal model using 1,536 intact trainval images and the original penalty of 0.01. We bilinearly upsample the 14 × 14 score grid to 224 × 224, ignore trimap class 3 and pool pixel counts over images before averaging foreground and background IoU. Each test JPEG is unique. None matches a training JPEG byte for byte.
* Even with RoPE off, each patch still occupies its original output slot. The segmentation head can recognize foreground using content. High mIoU alone cannot show that a patch knows its absolute coordinates.
* The plot and first correlations use 1,024 independently shuffled images from the pinned ImageNet repack, rows 8096–9119. At the same readout we score frozen linear predictors of patch index, row and column trained on the normal model with seed 0. The earlier offset study trained its frozen probes on the unedited **recovery** model, so their absolute accuracies are not interchangeable. Top-1 here uses unshuffled repack rows 7072–8095.
* Brackets give unadjusted percentile intervals over 4,000 paired whole-image bootstrap samples with seed 4132. They condition on the images used to fit the heads and the two checkpoints. This is an independent binary Pet evaluation. The team's shared dense suite and full ImageNet validation remain separate.

## Files and checks

* [Scores](onset_scores.csv) give active block indices, local edits, both mIoU scores, top-1, coordinate accuracy and SSDC. [Subsets](onset_subsets.csv) and [paired differences](onset_effects.csv) use mIoU points unless marked as fractions. The `fixed_minus_refit` rows subtract the paired contrast after refitting from the same contrast with the original head.
* [Rank comparisons](onset_associations.csv) include every switch point visible to the readout and the two sensitivity checks. The [shuffle table](onset_shuffles.csv) records both rules on the same 1,000 inputs. The [threshold table](onset_thresholds.csv) compares changing one cutoff with fitting a new linear readout.
* [Paired measurements](onset_pairs.npz) contain per-image counts in TN, FP, FN, TP order, classification hits, correct patch-index, row and column predictions per image and aggregate SSDC values. Each key begins with the model and condition. The `shuffle` arrays have batch and per-image columns, with one row per seed. [CPU tests](../../../../../tests/test_rope_onset.py) rebuild the tables and check the overlaps with both earlier studies.
* In a second process the [adapter](../../../../../project_code/src/experiments/rope/routing_recovery/onset_eval.py) reproduced the original foreground and background counts for every test image across 26 conditions and two models (190,788 comparisons). We also checked which blocks received RoPE in the native attention calls and repeated the original head fits.
