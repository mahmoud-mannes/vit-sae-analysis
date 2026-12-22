# Signed relative offsets carry a readable row signal

Fitting the probe in each condition changed the answer on all three models. With no rotations and fixed signed row and column tables, the new probe read the destination row above chance. Dropping just the row table brought row accuracy back to chance. The original frozen probe missed this signal. None of the fixed-table experiments passed the functional test. A separate comparison with native RoPE in reg1-gap did pass and warrants replication.

![Per-condition row probes and matched vertical tracking](middle.png)

## Which question does each probe answer?

**Per-condition probes** test whether a linear readout trained on the edited representation can recover the row. **Frozen probes** test whether the intact readout still works. Only the positional probes were adapted. All task readouts stayed frozen.

We used the intact network at 224 px, with each head's signed row and column tables fixed from 512 Pets training images. Each patch chooses other patches using unrotated content scores plus the relative offsets. Its attention weight on CLS or the register comes from unrotated scores, excluding the tables from that computation. The reverse read also uses unrotated keys. There is no wrapping, absolute embedding or patch ID in the readout. The readout sees the normalized input to block 11, so it can reflect edits through block 10.

| Row accuracy, % | ViT-B | ViT-S | reg1-gap |
|---|---:|---:|---:|
| Native model, probe fitted in condition | 34.60 | 22.04 | 39.99 |
| Tables with native prefix interactions and competition | 32.59 | 23.01 | 36.53 |
| All rotations and tables off | 7.16 | 7.21 | 7.125 |
| Column offsets only | 7.09 | 7.18 | 7.20 |
| Both offsets, per-condition probe | **11.87** | **13.02** | **14.17** |
| Both offsets, frozen intact probe | 6.71 | 6.73 | 6.39 |
| Gain over column-only, points [95% CI] | 4.78 [4.59, 4.98] | 5.84 [5.63, 6.05] | 6.97 [6.74, 7.19] |

Each model cleared both thresholds by more than three paired SE. Chance is 1/14 or 7.14%. All-off and column-only were within three SE of chance. All 18 frozen per-image count arrays reproduced the pilot exactly.

We used the existing P4 linear probe routine, seed 0, on independently shuffled images. The 600 training and 200 validation images are disjoint from the 1,000 test images. Exact patch, row and column classifiers each select their epoch on validation data. Intervals use 4,000 paired resamples of images. They quantify test-image uncertainty conditional on the trained probe. The data are the same as the earlier pilot, so this is a revised analysis of those images.

**Interpretation.** With shuffled content, the same relative offset rule sees different sets of available offsets at different positions on a finite grid. The result supports this geometry as a sufficient source of linearly decodable row information under the intervention. It leaves open how that information is computed across layers, whether it lives mainly at the outer rows and whether the native model uses it.

## Do the outer rows drive vertical tracking?

We moved an identical 8 × 8 thumbnail down two patches on a 14 × 14 canvas for each of 768 held-out Pets images. Predictions use the intact-trained mean-patch head. A score of 100 follows the true movement exactly, 0 predicts no motion and negative values indicate motion in the wrong direction.

We reversed signed row offsets for all heads in blocks 6–8 at 28 outer queries (rows 0 and 13) or 28 middle queries. The latter cover columns 1, 2, 11, 12 in rows 4–9, plus columns 2 and 11 in rows 3 and 10. Both sets stay blank in both placements. The middle set is near the left and right sides. This tests vertical distance to the top and bottom specifically. All patch keys remain available.

A second test flipped row signs at every patch in those blocks. We copied clean residuals after block 8 for the outer or middle set from the same placement, or for the outer set from the opposite placement of the same image. We required the flip to impair tracking and the same-placement outer copy to improve it as well as beat both control copies. Each planned contrast had to clear three paired SE in the predicted direction.

| Vertical movement or paired difference, points ± SE | ViT-B | ViT-S | reg1-gap |
|---|---:|---:|---:|
| Native RoPE | 63.78 ± 0.30 | 78.78 ± 0.65 | 58.41 ± 0.75 |
| Tables only | 18.15 ± 0.30 | 2.27 ± 0.58 | −9.10 ± 0.36 |
| Flip outer queries | 20.32 ± 0.32 | 10.22 ± 0.62 | −0.20 ± 0.41 |
| Flip middle queries | 12.91 ± 0.28 | 0.57 ± 0.55 | −11.51 ± 0.35 |
| Flip all queries | −11.84 ± 0.30 | 10.85 ± 0.57 | −5.49 ± 0.32 |
| After global flip, restore outer | −12.82 ± 0.37 | 4.42 ± 0.56 | −12.66 ± 0.39 |
| After global flip, restore middle | −1.12 ± 0.28 | 11.67 ± 0.56 | −1.74 ± 0.31 |
| After global flip, copy opposite placement at outer sites | −43.57 ± 0.66 | 16.46 ± 0.87 | 4.45 ± 0.54 |
| Extra cost at outer vs middle sites | −7.41 ± 0.18 | −9.65 ± 0.26 | −11.32 ± 0.25 |
| Gain from restoring outer sites | −0.98 ± 0.25 | −6.43 ± 0.24 | −7.17 ± 0.17 |
| Outer copy minus middle copy | −11.71 ± 0.29 | −7.25 ± 0.31 | −10.92 ± 0.25 |
| Outer copy minus opposite-placement copy | 30.75 ± 0.71 | −12.05 ± 0.66 | −17.10 ± 0.59 |
| Outer minus middle with donor size matched | −8.90 ± 0.28 | −7.19 ± 0.30 | −10.06 ± 0.23 |
| Extra cost at outer vs middle sites under native RoPE | −3.75 ± 0.09 | −2.19 ± 0.14 | 1.42 ± 0.19 |
| Gain from restoring outer sites under native RoPE | 0.01 ± 0.09 | 0.29 ± 0.13 | 5.30 ± 0.20 |

On the fixed-table vertical pairs, the biggest mismatch in aggregate head-output RMS across blocks 6–8 was 0.80%, 0.42%, 1.33% for B, S and reg1-gap, respectively. The limit was 5%. Per-head scales were fitted on 192 development images and kept fixed on the test images.

**ViT-B was primary.** Tracking improved after the outer flip and deteriorated after the middle flip. The outer copy beat the opposite-placement copy but did worse than the middle copy and the unpatched global flip. Matching the size of the donor updates did not change that ranking. With ordinary RoPE, the outer edit cost 0.63 points and the middle edit cost 4.38. The location of the edit matters, but the data do not support greater dependence on the top and bottom rows.

On ViT-S the global flip improved signed movement. Reg1-gap tracked in the wrong direction even before the flip. Those failures prevent interpreting the copy experiments as rescues. The placements put middle sites closer to the moving content, so greater sensitivity there would not establish a unique alternative mechanism. The auxiliary middle-copy gains in the CSV were computed after seeing B and are exploratory.

## A secondary result in native reg1-gap

Under ordinary RoPE, reg1-gap was the only model to clear all three functional comparisons. Reflecting row phases for the outer queries cost **1.42 ± 0.19** more movement points than for middle queries. The global flip cost 11.99 points. Copying the outer features back restored **5.30 ± 0.20** points and beat both the middle copy (**3.98 ± 0.25**) and opposite-placement copy (**6.36 ± 0.54**). Both comparisons also held when donor magnitudes were matched. The edge penalty exceeded its wrong-axis counterpart by 1.62 ± 0.21 points. Head-output RMS ratios stayed below 1.036 for the row edits.

This was a secondary model and the result depends on the control. The native comparison against the adjacent rows in the pilot was only 0.33 ± 0.20 points. Native attention also retains interactions with the register. This is a candidate for a disjoint replication with the shared evaluator. It does not overturn the fixed-table result or establish the mechanism in Naver B or S.

## Scope and reproduction

These results concern intact models with edited attention. They do not establish the cause of recovery after disabling early RoPE. The [earlier frozen-probe pilot](../README.md) includes a separate exploratory analysis of prefix attention. Its results describe transfer to a fixed readout. The next independent test should use the shared frozen box-center readouts with a translation split checked for overlap. No new ImageNet top-1 or segmentation scores are reported here.

See [all paired estimates](effects.csv), [blockwise perturbations](perturbations.csv) and [decision checks](decision.json). The attached archive includes the raw outcomes, fitted linear probe parameters and both replay scripts. The revised protocol is in `project_code/src/experiments/rope/p4_offsets/border/REVISION.md`.
