# Fixed signed offsets restore most of the classification loss from changing patch choice

On the original 5,000 ImageNet validation examples, the signed row and column tables restored **86.7% of the loss in ViT-B, 86.0% in ViT-S and 92.7% in reg1-gap**. All three passed the [rule fixed before scoring](../../../../../project_code/src/experiments/rope/p4_offsets/PAPER.md). Each recovered at least two thirds of its own loss and beat both scrambled distances and reversed signs by more than three paired standard errors.

![Official top-1 results for three RoPE models](classification/top1.png)

## What the experiment isolates

We turn off RoPE in blocks 0–5 and restore it in 6–11. In blocks 6–8 we change how each patch divides attention **among other patches and itself**. Each patch gives the prefix token its ordinary attention weight for the current input. The prefix token still reads the patches normally. This is CLS in the Naver models and a register in reg1-gap.

Removing rotation from the patch scores leaves the content dot product. We add two fixed lookup values, one for the signed row difference and one for the signed column difference. For example, a patch two rows above a second patch can have a different bias from one two rows below. The values come from the effect of RoPE on each head’s mean query and key, estimated once on 512 Oxford Pets training images. Each image still supplies its own content scores. ImageNet labels never enter the fit.

The recovered fraction is (signed − no offsets) / (ordinary recovery − no offsets). On B, for example, ordinary recovery scored 70.52%, removing offsets scored 35.10% and the fixed tables scored 65.82%. The gain was 30.72 of the 35.42 lost points. The all-off baseline answers a separate question. In all three models removing offsets in this mixed attention rule scores below turning RoPE off everywhere.

## Why the signs matter

| Signed tables compared with each control | ViT-B | ViT-S | Reg1-gap |
|---|---:|---:|---:|
| Gain over scrambled distances | 17.72 | 14.04 | 16.20 |
| Gain over reversed signs | 19.74 | 13.14 | 19.90 |
| Gain over symmetric offsets | 9.46 | 5.88 | 10.42 |

All differences are top-1 percentage points on the same images. Symmetrizing averages opposite offsets separately on each axis. It preserves the preference for particular distances and allows horizontal and vertical preferences to differ. The signed advantage here supports a contribution from direction. The remaining gaps to ordinary recovery are 4.70, 4.04 and 2.36 points.

**Scope.** This is a sufficiency test for a fixed substitute under a specific intervention. It does not establish that the model internally computes these exact tables, explain where an absolute origin comes from, or exclude use of the prefix token. Both prefix interactions remain active. The small changes in frozen coordinate accuracy also leave open whether a different readout could recover more position.

See [the full ImageNet analysis](classification/README.md) for the paired tests, later blocks, intact-model fit and held-out head groups. The [classifier replay](classification/top1.npz) contains correctness bits for all 31 conditions per model and no images.

## Frozen Pets check

Adding fixed row and column scores to content-based attention restored **93.3% of the loss in ViT-B and 99.5% in ViT-S** on 3,669 Oxford Pets images. Reversing the signs cost 13.83 and 11.45 mIoU points respectively. Spatial similarity alone missed that distinction. This supports a role for direction in this task. It leaves open how the models rebuild absolute coordinates.

![Segmentation, spatial similarity and row probe scores](controls.png)

| Frozen Pets mIoU | ViT-B | ViT-S |
|---|---:|---:|
| Normal model | 93.00 | 89.09 |
| RoPE off everywhere | 75.10 | 68.67 |
| Ordinary recovery | 91.57 | 80.13 |
| No offsets | 73.57 | 67.20 |
| Row only | 83.53 | 73.47 |
| Column only | 79.69 | 69.51 |
| Both signed axes | **90.37** | **80.07** |
| Scramble distance magnitudes | 81.89 | 70.49 |
| Reverse both signs | 76.54 | 68.62 |
| Average opposite directions per axis | 84.71 | 74.47 |

The recovered fraction divides the gain over no offsets by the loss from ordinary recovery to no offsets. On B the gain was 16.80 of 18.00 points. On S it was 12.87 of 12.93. These denominators differ from the gains over all-off, which were 16.48 and 11.46 for ordinary recovery. Mixing unrotated patch choice with native prefix attention can score below all-off.

| Gain from both signed axes, mIoU points with paired 95% intervals | ViT-B | ViT-S |
|---|---:|---:|
| Over scrambled distances | 8.48 [8.13, 8.84] | 9.58 [9.19, 9.98] |
| Over reversed signs | 13.83 [13.38, 14.26] | 11.45 [11.09, 11.80] |
| Over symmetric offsets | 5.66 [5.39, 5.93] | 5.60 [5.38, 5.81] |

The symmetric control preserves separate horizontal and vertical distance preferences. Scrambling preserves signs and zero. Intervals resample images in pairs across conditions 4,000 times, recomputing mIoU from the summed foreground and background counts. They describe test-image variation for fixed models and heads.

## Can later blocks compensate?

Extending the edits through block 11 moved B from 72.75 to 90.57 and S from 66.25 to 80.54 mIoU. The frozen readouts see the input to block 11, so this removes the opportunity for blocks 9 and 10 to compensate. Only the pending classifier test measures the last attention edit. With offsets estimated anew on the intact model and used in 0–11, B scored 93.47 and S scored 88.95. We used the intact-trained segmentation heads throughout. Reg1-gap has no original Pets head.

## What the position measurements show

The spatial measurements use 1,000 public repack images, with patch order shuffled independently per image. Each row lists no offsets, both signed axes and reversed signs, in that order. Probes were fitted on intact features and frozen.

| Model | SSDC | Exact position (%) | Row (%) | Column (%) |
|---|---|---|---|---|
| ViT-B | .513 / .708 / .694 | .86 / .90 / .88 | 11.37 / 12.04 / 11.62 | 7.47 / 7.54 / 7.50 |
| ViT-S | .301 / .486 / .526 | .83 / .84 / .88 | 10.51 / 10.70 / 10.65 | 8.21 / 8.24 / 8.29 |
| Reg1-gap | .343 / .609 / .624 | .89 / .88 / .93 | 10.14 / 10.59 / 10.56 | 8.36 / 8.19 / 8.19 |

Reversing signs increased SSDC on S and reg1-gap, even as top-1 fell by 13.14 and 19.90 points respectively. SSDC uses a separate shuffled sample, so this is a comparison across conditions. Exact chance is 0.51% and row or column chance is 7.14%. Above-chance frozen readouts and the possibility of a changed representation preclude claiming that absolute position disappeared.

## Verification and replay

All nine batch-shuffled SSDC anchors agreed with RB-0 to within 0.00000114. Across the two models the intact, all-off, recovery, no-offset and extended no-offset Pets scores differ by less than 0.007 mIoU from the [earlier window scores](../routing_recovery/window_check.csv) and [intact scores](../routing_recovery/window_scores.csv). The A100 ran the pinned Python 3.11 environment at 224 px. Table construction uses double precision for subtracting nearly equal scores after a single zero-offset check failed in float32. Model evaluation and saved biases use float32.

[All scores](scores.csv) · [Paired differences](effects.csv) · [Paired counts and SSDC](measurements.npz) · [GPU instructions](../../../../../project_code/src/experiments/rope/p4_offsets/README.md)

From the repository root, use NumPy and Matplotlib for CPU replay.

```bash
src=project_code/src/experiments/rope/p4_offsets/controls
out=results/runs/imagenet1k_val/rope_interventions/p4_offsets
python "$src/report.py" "$out"
python "$src/plot.py" "$out"
```
