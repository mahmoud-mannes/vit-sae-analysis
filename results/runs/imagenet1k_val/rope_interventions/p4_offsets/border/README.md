# The outer-row test failed on all three models

**Pilot with frozen probes and adjacent rows.** See the [revised comparison](middle/README.md) for probes fitted per condition and an object-free middle control.

The primary ViT-B comparison went in the opposite direction to the prediction. Reversing the signed row offsets for outer queries improved vertical tracking by 1.93 points, compared with 1.29 points for the same number of queries one row in. Restoring the outer rows after a global flip made tracking worse. These tests leave open whether other parts of the network use image boundaries.

![Planned boundary checks and exploratory gate decomposition](boundary.png)

## What was fixed before scoring

We used an intact 224 px model with the earlier per-head signed offset tables for conditional patch choice in all blocks. We removed rotation from both directions of prefix attention, including the patch scores competing with the prefix. We kept the prefix token and all keys available. The first question was whether this leaves a row signal that the intact model's probe can read. The second was whether the outer rows help track the same content when it moves.

The frozen row probe scored **6.71%, 6.73% and 6.39%** on 1,000 images with independent shuffles. All were below 7.14% chance and below the column-only control (7.14%, 7.19%, 7.08%). The fully unrotated model with no tables scored 7.11%, 7.17%, 7.13%. Systematic below-chance predictions can occur when a frozen readout transfers poorly. We cannot infer that all absolute information disappeared.

For the placement test, we moved the same thumbnail down two patches on a 14 × 14 grid. The compared rows stayed blank in both placements. We used the pooled readout trained on intact features, with 100 for perfect tracking, 0 for no predicted motion and negative scores for movement in the wrong direction. All-off movement was within 0.01 points of zero. Each of 768 held-out Pets images contributes one paired observation. The test images were used in earlier experiments.

| Vertical movement or paired change, points ± SE | ViT-B (primary) | ViT-S | reg1-gap |
|---|---:|---:|---:|
| Native RoPE | 63.78 ± 0.30 | 78.78 ± 0.65 | 58.41 ± 0.75 |
| Fixed tables without rotations | 18.15 ± 0.30 | 2.27 ± 0.58 | −9.10 ± 0.36 |
| Cost of a global row flip in blocks 6–8 | 29.99 ± 0.39 | −8.58 ± 0.77 | −3.62 ± 0.27 |
| Extra cost of flipping outer vs adjacent queries | −0.64 ± 0.21 | −6.51 ± 0.31 | −7.25 ± 0.22 |
| Outer restoration vs no restoration | −0.98 ± 0.25 | −6.43 ± 0.24 | −7.17 ± 0.17 |
| Outer vs adjacent restoration | +2.16 ± 0.32 | −3.27 ± 0.38 | −2.93 ± 0.19 |
| Outer vs opposite-placement restoration | +30.75 ± 0.71 | −12.05 ± 0.66 | −17.10 ± 0.59 |

The last four contrasts each had to be positive by more than three paired SE, alongside the other controls. We matched the change in head outputs using 192 development images. Held-out outer/adjacent RMS ratios, larger divided by smaller, never exceeded 1.0071 across the nine model-layer pairs for the primary edit. The limit was 1.05. On B, the outer copy after block 8 beat both control copies but reduced tracking from −11.84 to −12.82. It did not rescue performance. On S and reg1-gap the global flip itself increased signed movement.

With native RoPE, the extra cost of editing the outer rows was −1.61 ± 0.11, −1.05 ± 0.26 and +0.33 ± 0.20. Native reg1-gap improved by 5.30 ± 0.20 after outer restoration, but its outer-versus-adjacent cost fell short of three SE. No native model met the joint criterion.

## Exploratory follow-up on the same samples

After seeing the initial failure, we separated three components. Let C be a patch query's score for the prefix key. Let Z be the log sum of the exponentiated patch-to-patch scores. The fraction of attention assigned to the prefix is sigmoid(C − Z). R is the reverse direction, in which the prefix reads patches. The prefix is CLS for B and S and a register for reg1-gap. Each letter below means ordinary RoPE in that term. Other terms use unrotated scores. The fixed tables govern the conditional distribution among patches throughout. They never enter Z.

| Terms with RoPE | Row accuracy B / S / reg1-gap (%) | Pooled vertical movement B / S / reg1-gap (%) |
|---|---|---|
| None | 6.71 / 6.73 / 6.39 | 18.15 / 2.27 / −9.10 |
| C | 12.90 / 8.66 / 22.15 | 43.23 / 22.79 / −5.01 |
| Z | 12.80 / 10.93 / 11.95 | 22.19 / 41.83 / −13.05 |
| R | 6.70 / 6.72 / 6.44 | 19.44 / 2.39 / −8.47 |
| C + Z | **28.71 / 20.09 / 31.94** | **42.77 / 78.92 / 26.94** |
| C + R | 12.87 / 8.83 / 22.03 | 43.86 / 24.02 / −4.49 |
| Z + R | 12.87 / 11.00 / 11.90 | 24.76 / 45.47 / −11.98 |
| C + Z + R | 28.72 / 20.61 / 31.86 | 44.51 / 83.74 / 27.53 |

Turning on C and Z together increased pooled tracking by **24.61 ± 0.36, 76.65 ± 1.01 and 36.04 ± 0.95** points versus no rotation. The reverse direction alone barely moved the patch row probe, but it raised tracking **read from the prefix itself** by 21.32, 19.88 and 14.94 points. Which token we read matters. On B, C alone already tracked 43.23% of the movement despite only 12.90% row accuracy.

The results implicate the patch-to-prefix weight in the transfer of these readouts under fixed patch choice. They do not establish a unique source of absolute position, equivalence to native RoPE, or the mechanism of recovery after early RoPE removal. Z includes content-dependent relative patch scores and could itself carry boundary cues. This experiment did not measure classification or segmentation. The earlier [5k results](https://github.com/mahmoud-mannes/vit-sae-analysis/pull/10) kept all three terms native.

## Verification and next test

All nine prior probe reference arrays reproduced exactly. The no-table, joint-permutation, native forward and identity-copy checks passed. The normalized input to block 11 sees changes through block 10. The pooled head stayed frozen. We fit the missing register-model placement head on intact features only. See [the decisions](decision.json), [all paired effects and 95% image bootstrap intervals](effects.csv) and [the size of each edit](perturbations.csv).

The next confirmation should use the shared frozen box-center evaluator with the same fixed tables. Compare no rotations, C, Z, R, C + Z and all three with native and all-off controls. Pin the translation split first and report overlap with the 768 images here. Include segmentation as a separate downstream outcome. Treat the gate analysis as exploratory until a disjoint test.
