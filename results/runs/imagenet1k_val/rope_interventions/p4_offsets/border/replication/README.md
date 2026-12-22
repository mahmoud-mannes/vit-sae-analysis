# Direction reverses on ViT-B. The reg1-gap effect depends on the comparison sites.

On 768 Oxford Pets images disjoint from the tracking pilot, reversing the signed row offsets in blocks 6–8 reversed the mean vertical tracking signal on ViT-B. Flipping column offsets preserved its direction. In native reg1-gap, editing outer rows hurt more than editing blank patches in middle rows. The comparison with immediately adjacent rows remained inconclusive.

![Replication outcomes and matching checks](replication.png)

## Design and scope

The primary outcome is the percentage of the true vertical displacement tracked by the original **frozen pooled placement head** at the normalized input to block 11. The same thumbnail moves down two patches on a 14 × 14 canvas. For normalized predictions the score is 700 times the difference between the lower and upper predicted y. Zero means no movement and negative values indicate reversal. This is a signed response, not an accuracy score.

We fixed [the two questions](../../../../../../../project_code/src/experiments/rope/p4_offsets/border/REPLICATION.md) and [implementation choices](../../../../../../../project_code/src/experiments/rope/p4_offsets/border/PRELAUNCH.md) before testing, in commit 636db8c. The sample uses Oxford test indices [1920, 2688) after the repository's seeded permutation. These images appeared in earlier work on other tasks. There was no image-ID overlap with the earlier placement pilot, original sample, development data or training data. Decoded RGB checks verified uniqueness among 4,032 source images.

Each paired difference uses one observation per source. All required contrasts must exceed three paired SE in the predicted direction. The intervals below are paired 95% percentile intervals from 4,000 whole-image bootstrap samples, seed 4132. The shared dense evaluator was unavailable. This is a replication on a separate sample with the existing evaluator.

## 1. Reversing row offsets reverses pooled tracking on ViT-B

Use intact-fit signed tables for conditional patch choice throughout, with all rotations disabled, including both prefix directions and the scores competing with the prefix. Flip the sign of the row or column offset at every query in blocks 6–8. Both edits retain the unrotated content term.

| Frozen placement readout | Native RoPE | Tables | Row flip | Column flip |
|---|---:|---:|---:|---:|
| ViT-B, primary | 63.99 | 18.33 | −12.32 | 19.73 |
| ViT-S | 78.13 | 2.93 | 10.99 | 2.97 |
| reg1-gap | 58.17 | −8.96 | −5.24 | −9.45 |

On ViT-B the row flip cost **30.65 points [29.92, 31.39]** versus unchanged tables. The column-flip score exceeded the row-flip score by **32.05 points [31.30, 32.82]**. All five checks passed. Of 756 initially positive predictions, 712 became negative under the row flip and zero under the column flip. The counts are descriptive. The paired tests use all 768 images. ViT-S and reg1-gap did not show this pattern on the pooled readout. The auxiliary CLS readout on S did show a reversal, from 3.43 to −2.12.

## 2. Native reg1-gap replicates against the middle set

Under ordinary RoPE we reflected the row phases for conditional patch choice in blocks 6–8. Prefix interactions remained native. We compared 28 blank queries in rows 0 and 13 against 28 blank side patches in rows 3–10. Separately we compared the outer rows with rows 1 and 12. Per-head scales were estimated on 192 development images for each comparison. For restoration, the impaired run reflects the row phases at every patch. After block 8 we copy clean patch residuals from the same image and leave the register alone.

| Native reg1-gap, middle reference | Tracking points ± paired SE | 95% interval |
|---|---:|---:|
| Cost of the outer edit | 3.37 ± 0.13 | [3.11, 3.62] |
| Extra cost over middle edit | **1.17 ± 0.18** | [0.80, 1.51] |
| Extra row cost minus extra column cost | 1.45 ± 0.20 | [1.05, 1.84] |
| Global flip cost | 11.97 ± 0.42 | [11.14, 12.82] |
| Outer copy gain over impaired run | **5.37 ± 0.20** | [4.98, 5.75] |
| Outer copy over middle copy | 3.84 ± 0.24 | [3.37, 4.32] |
| Outer copy over opposite placement | 6.93 ± 0.50 | [5.96, 7.91] |

All seven contrasts passed, with at most 1.54% RMS mismatch across heads per layer and axis. Matching donor update sizes preserved both copy advantages. The effect was model-specific. In native B and S the outer edit cost **3.79 and 2.60 points less** than the middle edit.

Against **adjacent rows**, the reg1-gap extra cost was 0.5550 points with SE 0.1852, narrowly below three SE. The block 8 column control had a 5.83% mismatch, exceeding the 5% tolerance. This leaves the outermost-row claim unresolved. The middle comparison alone cannot separate vertical edge distance from proximity to the displaced object.

## 3. Provisional box-centre checks

We froze two additional pooled ridge readouts trained on intact features, using the center of the tight class-1 rectangle from each resized trimap. One used four placements per training image and the other used whole natural images. Two training and two test masks had no foreground at this resolution. They were excluded from box fitting and absolute error as applicable. All translations have known displacement, so movement uses all 768 images.

* The translated-box readout on B tracked **19.36%, −11.94%, 20.69%** under tables, row flip and column flip. Of 758 initially positive pairs, 703 reversed for rows and none for columns. On native reg1-gap it passed the middle comparison with 0.62 ± 0.19 extra cost and 4.88 ± 0.20 copy gain. It shares the adjacent matching failure.
* The natural-image readout barely tracked the translated thumbnails even in native models. The scores were 0.43%, 0.48% and −0.35% on B, S and reg1-gap. The tiny movement on S cleared the statistical middle rule for that auxiliary head. Its scale makes it weak evidence for useful localization. Neither provisional head substitutes for confirmation with the team suite.

## 4. Exploratory patch and CLS swaps on ViT-B

We crossed the residual states immediately after block 8 of the fixed-table and row-flipped runs. All later layers then evolved normally. Each column reports movement from its own frozen readout.

| State after block 8 | Patch pool | CLS |
|---|---:|---:|
| Clean | 18.33 | 3.43 |
| Flipped | −12.32 | −2.23 |
| Clean patches, flipped CLS | 18.20 | −0.38 |
| Flipped patches, clean CLS | −12.13 | 1.77 |
| Clean patches from opposite placement, flipped CLS | −18.28 | −3.22 |

The pooled signal followed the patch donor. On the CLS readout, restoring patches improved tracking by 1.85 points. Restoring CLS improved it by 4.00 points. The difference was **2.15 ± 0.12 paired SE**. This suggests some of the CLS signal was already present by block 8.

To check the swaps directly, run this from the directory containing [paired_y.npz](paired_y.npz). Each array contains the two normalized y predictions for each of 768 sources, ordered by placement and then by readout (pooled, CLS).

```python
import numpy as np

with np.load("paired_y.npz", allow_pickle=False) as data:
    movement = {k: 700 * (v[:, 1].astype(float) - v[:, 0]) for k, v in data.items()}
for k, v in movement.items():
    print(k, v.mean(0))
diff = movement["cross_prefix"][:, 1] - movement["cross_patches"][:, 1]
print("CLS advantage and paired SE", diff.mean(), diff.std(ddof=1) / np.sqrt(len(diff)))
positive = movement["tables"][:, 0] > 0
print(positive.sum(), *(sum(movement[k][positive, 0] < 0) for k in ("row", "col")))
```

Separately, we kept the flipped patch trajectory fixed and supplied clean patch keys or values only to the CLS query in blocks 9 and 10. Same-placement keys alone changed the CLS score by −0.46 points, values alone by +2.99 and both by +1.98. The joint substitution beat the opposite placement by 2.98 ± 0.16 points. Opposite-placement keys or values in isolation produced extreme scores (+19.31 and −82.24). Mixing keys and values from different placements can disrupt their correspondence. A values-only explanation would overstate these data. These swaps measure location readout, and do not determine what CLS uses for ImageNet classification.

## Evidence

See [paired estimates](effects.csv), [decisions by readout](decision.json), [sign counts](signs.csv), [matching diagnostics](rms.csv) and [replay instructions](../../../../../../../project_code/src/experiments/rope/p4_offsets/border/REPRODUCE.md). The separate archive includes the paired outputs, head coefficients, source IDs, file hashes, CPU replay and a Git patch based on the PR 10 head.
