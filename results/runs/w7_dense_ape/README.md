# W7 APE interventions on Oxford-IIIT Pet at 224 px

> **Updated single-axis matched controls.** For results that exclude the full union of row and column features, use the [corrected controls and paired comparisons](../w7_dense_ape_union_controls/). This directory preserves the original runs from PR #18. The direct positional edits, resampling conditions and both-axis controls are unchanged.

**The placement heads track the pet much better when the selected features stay at the correct patch location.** Across all five models and four SAE configurations, borrowing the features from the same location in another image beat shuffling them across locations in the same image. This held for both vertical and horizontal moves, including when scored by absolute error.

Adding back the SAE reconstruction error after zeroing the selected features improved segmentation in all 20 model–SAE combinations. Signed tracking rose in 9 of 20 vertically and 7 of 20 horizontally. The results support a role for the spatial arrangement of the selected features. They leave open what other information the residual carries.

[How to reproduce](REPRODUCE.md) · [Condition scores](tables/scores.csv) · [Paired contrasts](tables/contrasts.csv) · [Per-image arrays](outputs/)

## What changes when the reconstruction error is added back?

The SAE edits the residual stream entering block 2. With original activations `x`, SAE reconstruction `r` and edited reconstruction `r′`, the two outputs are `r′` and `x + (r′ − r)`. Each arrow shows the effect of adding back `x − r` after zeroing the positional latents. The table uses the original top-64, 5× SAE and the union of the row and column feature sets.

| Model | Intact mIoU | No PE mIoU | Edited mIoU | Vertical tracking | Horizontal tracking |
|---|---:|---:|---:|---:|---:|
| Supervised | 93.87 | 48.09 | 70.01 → 80.28 | 18.66 → 3.77 | 0.77 → −9.64 |
| DINO | 96.68 | 92.20 | 33.31 → 92.92 | 2.10 → 21.16 | 1.73 → 28.21 |
| AugReg | 94.87 | 53.72 | 77.13 → 80.75 | −11.71 → −15.73 | 3.94 → −1.05 |
| SAM | 96.37 | 53.16 | 73.68 → 83.94 | 3.85 → −0.54 | 5.50 → −11.81 |
| DeiT-III | 92.64 | 50.58 | 52.79 → 73.97 | 2.43 → 31.98 | 21.92 → 10.79 |

Tracking is the signed percentage of the known displacement followed by the frozen pooled head. A negative value means the prediction moved the wrong way on average. Values above 100 indicate overshoot. Direction and distance can diverge. For example, the supervised model followed only 18.66% of the vertical move before the residual was restored, but got the direction right on 90% of pairs.

**DINO illustrates why the matched control matters.** Its unedited SAE reconstruction already reduces segmentation to 51.46 mIoU. Restoring the residual raises mIoU by 59.61 points after the positional edit and by 61.53 after the matched random edit. The large gain alone cannot tell us which information was lost. See [paired residual effects](tables/residual.csv) for all configurations.

## Does preserving the patch location help?

Both resampling edits add the reconstruction error back. The same-position edit takes selected latents from another image at the corresponding patch slot. The different-position edit permutes patch slots within the image. The donor image also changes between conditions, which limits what we can infer about the mechanism.

Each entry gives vertical / horizontal tracking with the same top-64, 5× SAE. Differences are in points ± one paired standard error over 1,000 source images.

| Model | Intact | Same slot | Shuffled slots | Vertical difference | Horizontal difference |
|---|---:|---:|---:|---:|---:|
| Supervised | 71.85 / 47.44 | 71.02 / 47.74 | 9.49 / −0.40 | 61.53 ± 0.87 | 48.14 ± 0.99 |
| DINO | 95.00 / 90.04 | 95.18 / 90.59 | 20.60 / 23.88 | 74.58 ± 0.63 | 66.71 ± 0.73 |
| AugReg | 84.40 / 38.90 | 84.57 / 38.88 | 0.18 / 3.18 | 84.39 ± 0.70 | 35.70 ± 0.64 |
| SAM | 94.52 / 92.84 | 92.72 / 92.28 | 7.96 / 2.50 | 84.76 ± 0.53 | 89.78 ± 0.70 |
| DeiT-III | 96.21 / 67.25 | 96.01 / 66.88 | 9.48 / 8.59 | 86.53 ± 0.82 | 58.28 ± 1.15 |

As a post hoc check against overshoot, we measured absolute error per move as a fraction of the true displacement. Across the 20 both-axis configurations, same-position swaps reduced [absolute error](tables/resampling_error.csv) by 60.57–86.89 points vertically and 26.25–90.42 horizontally. The configurations share test images. Counts across configurations are descriptive.

## Which axis is affected?

With the residual restored, the row edit reduced vertical tracking more than the column edit in all 20 comparisons. The converse held for horizontal tracking. The [direct paired comparisons](tables/axis_specificity.csv) avoid a random baseline. Row and column sets can differ in size and share features.

For the supervised model with the original SAE, removing row features gave −0.23 / 51.32 tracking. Removing column features gave 74.86 / −6.98. The intact head scored 71.85 / 47.44.

**Control caveat.** The runner excludes the targeted features when drawing controls matched on firing rate and activation mass. In all 40 single-axis comparisons, matched draw 0 includes at least one feature selected for the other axis. A control can therefore hurt the other axis. All 100 matched draws for the both-axis edits exclude the full union. Only draw 0 has the reconstruction error added back, so paired errors quantify variation over images, not over random draws. See the [feature overlap audit](tables/feature_overlap.csv).

## Coverage

The 15 JSON files contain five models × three feature selections. Each includes three direct conditions and 14 conditions for each of four SAEs, giving 885 NPZs. Each run evaluates 3,669 test images for segmentation, 3,662 valid box centres and 1,000 placement sources. The JSONs also include prefix-token readouts, leakage, box-centre errors and all comparisons with intact performance.
