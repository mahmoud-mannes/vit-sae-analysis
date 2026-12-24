# Corrected W7 matched controls for row and column edits

**Use these results for the single-axis matched controls from [PR #18](https://github.com/mahmoud-mannes/vit-sae-analysis/pull/18).** The original sampler could pick column features for a row control and vice versa. Here every matched draw excludes all features identified for either axis. The [original positional edits, resampling experiments and both-axis controls](../w7_dense_ape/) are unchanged.

**The axis effect survives the correction.** On Oxford-IIIT Pet at 224 px, removing row features hurt vertical tracking more than removing column features after subtracting each edit's matched control. Horizontal tracking showed the reverse. This held for all five models and all four SAE settings, both for signed tracking and for absolute error per move.

[Corrected scores](tables/single_axis_draw0_err.csv) · [Tracking and error](tables/pooled_tracking.csv) · [Adjusted axis effects](tables/adjusted_specificity.csv) · [Draw IDs](tables/matching.csv) · [Reproduction and definitions](METHOD.md)

## How much did the controls change?

Adding back the SAE reconstruction error, the corrected control reduced absolute error on the **other** axis in 38 of 40 comparisons. For example, the SAM column control below originally removed four row features among its 12 latents. That control alone reduced vertical tracking to 29.24% of the true displacement. The corrected control tracked 98.39%.

| Model and SAE | Control | Movement measured | Original tracking | Corrected tracking |
|---|---|---|---:|---:|
| SAM, top-64, 8× | Column | Vertical | 29.24% | 98.39% |
| DINO, top-64, 5× | Column | Vertical | 48.82% | 96.43% |
| Supervised, top-64, 5× | Row | Horizontal | 30.24% | 47.54% |

## How much more does the positional edit hurt?

Each entry is the corrected control score minus the score after zeroing the selected positional features. Both edits add back the reconstruction error. The table uses the default top-64, 5× SAE and frozen pooled placement head. Values are points ± one paired standard error over 1,000 source images.

| Model | Vertical tracking, row edit | Horizontal tracking, column edit |
|---|---:|---:|
| Supervised | 66.13 ± 0.40 | 53.89 ± 0.37 |
| DINO | 75.82 ± 0.28 | 55.23 ± 0.48 |
| AugReg | 89.56 ± 0.46 | 24.49 ± 0.28 |
| SAM | 97.53 ± 0.23 | 99.62 ± 0.26 |
| DeiT-III | 66.02 ± 0.48 | 56.37 ± 0.79 |

For the [axis comparison](tables/adjusted_specificity.csv), take the gap above and subtract the gap for the other edit on the **same movement**. Across all four SAEs the smallest difference with the reconstruction error restored was 11.21 ± 0.54 points for horizontal motion on AugReg, top-96, 8×. All 40 differences exceeded three paired standard errors. The same pattern held when averaging the five draws without the reconstruction error. These are descriptive follow-up checks on shared images.

For segmentation on 3,669 images, the corrected control exceeded the positional edit by 0.06–4.13 mIoU points with the reconstruction error restored. In 37 of 40 cases the gap exceeded three paired bootstrap standard errors.

## Scope and limitations

- Of 200 single-axis draws, 193 overlapped the other feature set. All 40 first draws also supplied an error-preserving condition. We reran those **233 conditions** and reused the seven clean draws and all 120 both-axis conditions. The [index](tables/index.csv) locates the final predictions for all 360 matched conditions. The [full table](tables/contrasts.csv) contains all 29 metrics per condition.
- No final matched draw contains a selected row or column feature. Restricting the pool made the firing-rate and activation-mass matches less close in all 193 replacements. Mean standardized distance increased from 0.167 to 0.207. A change in score cannot be attributed solely to removing the overlap.
- Only draw 0 adds the reconstruction error back. Its standard errors measure variation over images, leaving uncertainty over random draws unresolved. The selected sets can share features, and unselected latents can still carry positional information.
