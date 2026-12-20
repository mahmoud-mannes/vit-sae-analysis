# Patch choice and row decoding respond to different parts of attention

[How the patch → CLS edit works](README.md#what-did-we-change) · [Normal and all-off baselines](BASELINES.md) · [Code and replay](../../../../../project_code/src/experiments/rope/routing_recovery/README.md) · [Holdout design](../../../../../project_code/src/experiments/rope/routing_recovery/GATE.md)

The original test found that restoring which patches a patch reads helped segmentation. How much of that benefit could we get from a simple preference for patches above or below it, without looking at the current image to calculate that preference?

A 224-pixel image has 14 patch rows. A patch can look up or down by at most 13 rows. Counting zero, that gives **27 possible signed offsets**. We estimated one attention score adjustment for each offset and head, then used the same table for every test image.

On the **same 768 ViT-B images** used for this follow-up, normal scored **92.36 mIoU**, all RoPE off scored **74.49**, and turning RoPE on at block 6 scored **90.86**. The extra row edit in six heads brought that last score down to **88.20**. These are different images from the original 768.

| Where we used the table | ViT-B mIoU | Change from 88.20 | Change in row accuracy |
|---|---:|---:|---:|
| Let each patch prefer certain offsets when it reads other patches | 90.61 | +2.42 | −0.02 points |
| Let the offsets available at each row change how much the patch reads from CLS | 88.30 | +0.10 | +6.56 points |

The differences use unrounded scores. Near the top of the grid, most available rows are below the query. Near the bottom, most are above it. The second test uses that asymmetry without moving a patch or joining opposite edges. The first helped segmentation and classification more. The second made the row easier to decode. ViT-S showed the same split.

![Paired differences in mIoU, classification, row accuracy and spatial similarity](four_metrics.png)

## Two uses of the same relative bias

Withhold RoPE in blocks 0–5, then disable row rotation in the [six RB-7 heads](../rb7/rb7_report.md) for patch-query interactions. Retain column rotations. A query's output combines the CLS value with a conditional mixture of patch values **M**. The CLS weight is `sigmoid(C − Z)`, where **C** is the score for the CLS key and **Z** is the log-sum-exp of patch scores. Restoring C and Z together (CZ) restores the local gate. Each intervention uses the current incoming states.

Estimate one mean query and key per head on 600 independently shuffled training images. Compute the difference in patch scores with and without row rotation for this fixed pair. The difference depends only on signed row separation, giving a table B from −13 to +13. The two new interventions start with all three terms impaired.

* **Fixed offset in M.** Add B(query row − key row) only inside the softmax over patches. Leave C and Z impaired. The remaining logits and values still depend on content.
* **Grid profile in Z.** A query near an edge has a different set of available offsets. For each query row, take the log-sum-exp of B over the 14 available key rows and subtract the mean over query rows. Add that centered profile to Z alone. Leave C and M impaired. The image and attention graph stay unchanged.

![Signed relative biases and the corresponding centered finite-grid profiles for all twelve heads](bias_profiles.png)

The right panel gives a testable prediction from the finite grid. Injecting it demonstrates that this particular profile can change decoding. It does not establish that the model generates the same profile internally, or that this is its only source of position. An opposite shift in C would give the same gate change.

## Independent holdout at 224

Each row gives a paired difference in points with an unadjusted 95% interval. The segmentation head is our frozen two-class Oxford-IIIT Pet readout. The classification sample is from a [256-pixel ImageNet repack](https://huggingface.co/datasets/benjamin-paine/imagenet-1k-256x256). The probe and SSDC use a separate set of independently shuffled inputs. The shared dense benchmark and full original ImageNet validation set remain untested.

| Difference | Model | Pet mIoU, 768 | Top-1, 5,000 | Frozen row accuracy, 1,024 |
|---|---|---:|---:|---:|
| M − CZ | S | +6.14 [5.55, 6.75] | +11.20 [10.20, 12.20] | −2.54 [−2.63, −2.44] |
| M − CZ | B | +3.00 [2.59, 3.41] | +5.74 [4.96, 6.56] | −9.17 [−9.32, −9.03] |
| Fixed − neither | S | +7.20 [6.64, 7.78] | +10.14 [9.24, 11.08] | +0.11 [0.05, 0.18] |
| Fixed − neither | B | +2.42 [2.11, 2.74] | +5.00 [4.28, 5.72] | −0.02 [−0.08, 0.03] |
| Grid − neither | S | +0.06 [0.02, 0.10] | −0.02 [−0.26, 0.20] | +1.79 [1.73, 1.84] |
| Grid − neither | B | +0.10 [0.06, 0.15] | +0.18 [−0.08, 0.44] | +6.56 [6.46, 6.67] |

The fixed term remained **1.70 / 0.52 top-1 points below full M** on S / B. Its mIoU difference from M was +0.15 [−0.05, 0.37] / −0.26 [−0.36, −0.17]. Reversing the sign of the *displacement* cost 10.84 / 6.94 top-1 points versus the correctly oriented table. Three row relabelings preserving the pairwise score histogram cost 8.13 / 4.21 points on average. The grid profile beat the three permuted profiles by 1.46 / 6.17 points of row accuracy.

**What does CZ restore?** Restoring Z alone gained 2.09 / 7.11 row points versus neither. The direct CLS score C alone gained 0.46 / 2.09. Z also helped more with M already restored. Across all six restoration orders, Z accounted for 2.25 / 7.18 row points and C for 0.63 / 2.14, while M accounted for 12.07 / 5.99 top-1 points. These marginal effects depend on the chosen decomposition.

**SSDC and exact position.** SSDC favored M on S (0.504 vs 0.465) and CZ on B (0.629 vs 0.674). The same 1,024 images favored CZ on 196-way exact accuracy in both models, 1.15% vs 0.94% on S and 1.82% vs 1.01% on B. Chance is 0.51%. The task gains coexist with weak absolute decoding. The tests cannot determine whether any downstream computation requires absolute coordinates.

## How the comparison developed

* **Probes.** A separate 600/200/200 image split trained, selected and tested linear classifiers at the normalized input to block 11. On the 200 test images M minus CZ was −0.26 / −0.76 exact points and −2.49 / −9.11 row points with the unedited recovery readout frozen. Refitting in each arm gave −0.31 / −0.63 and −2.12 / −7.20. The ordering held across all three optimizer seeds and on the earlier 1,024 shuffled transfer images. Frozen column accuracy changed by −0.004 / −0.093 points for the row edit. Disabling all rotations and shuffling training labels separately gave near-chance scores. Column edits also affected row decoding, so axis specificity is incomplete.
* **Pooled localization.** On 767 valid original Pet masks, M reduced vertical centroid error versus CZ by 0.16 / 0.51 percentage points of image height. The head saw only the mean patch vector. In the final holdout (766 valid masks) the reductions were 0.21 / 0.57. ViT-B's unedited recovery advantage over a constant prediction had an interval including zero. Horizontal localization was weak on the original split. Treat this as a diagnostic.
* **Controlled translation.** Move the same thumbnail four patch rows on an unchanged canvas. With the frozen pooled head, M recovered 17.1% / 23.5% of the true displacement and CZ recovered 19.0% / 24.7%. Unedited recovery predicted the direction correctly on 98.4% / 99.6% of pairs in a post hoc ordering check, yet absolute side accuracy was 51.2% / 55.6% compared with 99.0% / 98.6% with early RoPE intact. All rotations off gave effectively zero displacement. Direction and absolute localization differ here.
* **Distance.** On another 768 Pets and 1,024 repack examples, M beat CZ by 6.29 / 2.80 mIoU and 13.09 / 5.96 top-1 points. With the CLS gate clean, splitting radius-two routing into local mass, choice within the radius and choice outside gave 1.42, 1.97, 3.54 mIoU points on S and 0.50, 0.81, 1.56 on B. Outside mattered more at radius two, inside at radius four. The sets have unequal counts. A single cutoff cannot support a purely local explanation.
* **Offset expansion.** On that same sample, the mean-only term in the bilinear expansion with the CLS weight clean gained 7.15 / 2.61 mIoU and 10.16 / 5.47 top-1 points over CZ. That result motivated testing the fixed offset with the gate still impaired on the independent holdout above.

## Resolution

The same 768 final holdout masks and frozen readout were used at each size. Unedited recovery mIoU fell from 79.56 to 70.11 to 59.15 on S and from 90.86 to 87.28 to 78.76 on B at 224, 320 and 448. M minus CZ was 6.14, 6.95, 4.10 on S and 3.00, 5.72, 8.41 on B. Larger gaps alone cannot establish better extrapolation.

At 448, interpolating the fixed table to keep displacements in image units beat extending it in patch units by 1.75 [1.50, 2.00] / 1.56 [1.39, 1.74] mIoU. Both edits still had the CLS gate impaired. This motivated a direct test with native attention on a disjoint sample.

**Intact model.** On the earlier distance sample, add only the difference between interpolated and native biases inside the conditional patch softmax. Preserve the native CLS gate and all rotations. At 448 this raised mIoU slightly on both models. Top-1 point estimates fell. At 320 the mIoU changes were −0.04 / +0.02 points. These results do not support a general extrapolation benefit.

| 448, early RoPE intact | Unedited → corrected mIoU | Paired change | Unedited → corrected top-1 | Paired change |
|---|---:|---:|---:|---:|
| S | 85.77 → 86.09 | +0.31 [0.25, 0.38] | 71.68 → 71.48 | −0.20 [−1.27, 0.88] |
| B | 91.62 → 91.79 | +0.16 [0.12, 0.21] | 79.39 → 78.52 | −0.88 [−1.76, −0.10] |

With early rotations **withheld**, the same correction raised mIoU by 1.25 / 1.92 points at 448. Top-1 changed by −0.10 / +1.46 points from low baselines of 7.23% / 29.30%. Classification here uses 1,024 upsampled repack examples. It tests a larger input grid with limited source detail. The [design and sign-reversal control](../../../../../project_code/src/experiments/rope/routing_recovery/INTACT.md) specify the tested change.

## Reading the measurements

Intervals resample source images jointly over 4,000 draws. Pool confusion counts before computing the two class IoUs. Average optimizer seeds within each image. SSDC is a single aggregate over the sample with no patch-pair intervals. Intervals condition on checkpoints and fitted readouts. These are related follow-ups, with no multiple-comparison correction.

* [Gate and fixed-bias scores](gate_arms.csv), [contrasts](gate_effects.csv) and [head tables](bias_terms.csv). The fixed-versus-grid contrast was examined after seeing the individual arms. The original sample, distance sample and final holdout have separate image IDs. Before scoring we replaced repack row 12017, an exact repeat of 3088, with 14120.
* [Position scores](position_readouts.csv), [paired effects](position_effects.csv) and [individual seeds](position_seeds.csv). `test` denotes the 200 images, `transfer` the earlier 1,024 shuffled inputs. [Localization](localization.csv) includes pooled and CLS readouts. MAE is lower-is-better here. Other task files negate MAE so positive changes are gains. Ordering ties below 0.0001 of image height or width receive half credit.
* [Second task sample](fresh_tasks.csv), [routing arms](routing_arms.csv), [routing contributions](routing_contributions.csv), [offset arms](offset_arms.csv) and [offset effects](offset_effects.csv). Both factorial decompositions span CZ to unedited recovery, holding the gate clean. See the [distance](../../../../../project_code/src/experiments/rope/routing_recovery/DISTANCE.md) and [offset](../../../../../project_code/src/experiments/rope/routing_recovery/OFFSET.md) designs for bit order.
* [Scale scores](scale_arms.csv), [paired changes](scale_effects.csv), [native attention scores](intact_arms.csv) and [native attention effects](intact_effects.csv). The second task sample supplies the direct high-resolution check.
* [Paired arrays](followup_pairs.npz) and [offline tests](../../../../../tests/test_rope_routing.py) contain per-image counts, readout outputs, and checks for the reported contrasts. No images or model weights are required to recompute them. The GPU audit repeated seed 0 in a separate process with identical clean weights and held-out counts. The external adapter matched the reference logits and block-11 features in 240 comparisons.

### Paired array conventions

Load with `numpy.load("followup_pairs.npz", allow_pickle=False)`. Within each split the examples are in the same order across models and arms. `cm` stores TN, FP, FN, TP by image, `correct` stores binary top-1 outcomes, and `probe` stores counts out of 196 in exact, row, column order with optimizer seed first. For example, `gate_base_fixed_probe` is 3 × 1,024 × 3. `location` predictions are ordered by example, readout (mean, CLS), then axis (row, column). The four placements of a source image are consecutive. `distance` and `offset` reuse their endpoints. `scale` reuses the 224 counts in `gate`. `intactbias` uses both early windows on the distance sample. The archive includes the comparisons checked by the CPU tests. The full arm sweep and readout fits can be regenerated with the GPU runner.
