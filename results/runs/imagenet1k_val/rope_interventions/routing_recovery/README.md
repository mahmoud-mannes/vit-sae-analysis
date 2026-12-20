# Which part of RoPE attention restores task performance?

[Code and reproduction](../../../../../project_code/src/experiments/rope/routing_recovery/README.md) · [RB-7 head sets](../rb7/rb7_report.md)

**[Follow-up with position probes and independent task samples](FOLLOWUP.md).** A fixed signed row-offset bias recovered much of the task performance. Feeding the finite-grid pattern from the same bias into the CLS weight instead improved row decoding more. The follow-up includes four metrics, frozen localization, resolution controls and per-image measurements.

On both Naver checkpoints, restoring the conditional mixture of patch values (M) preserved more task performance than restoring the attention weight on CLS (C+Z). On ViT-B, the spatial similarity metric SSDC favored the opposite edit, including on a fresh shuffled sample. These experiments separate two functions of the same heads. They do not establish whether the heads represent absolute coordinates.

![Paired task comparisons, resolution sweep and shuffled-patch SSDC](results.png)

## Held-out tasks at 224

Blocks 0–5 lack RoPE during recovery. In the six RB-7 heads we remove row rotations for patch-query interactions, then restore the indicated component locally. The unedited recovery arm keeps the early window intervention. Values and CLS queries are unchanged at each edit site.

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
