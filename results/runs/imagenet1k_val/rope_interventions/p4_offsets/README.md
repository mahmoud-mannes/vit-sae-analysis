# Signed patch offsets restore most of the lost Pets segmentation performance

Adding fixed row and column scores to content-based attention restored **93.3% of the loss in ViT-B and 99.5% in ViT-S** on 3,669 Oxford Pets images. Reversing the signs cost 13.83 and 11.45 mIoU points respectively. Spatial similarity alone missed that distinction. This supports a role for direction in this task. It leaves open how the models rebuild absolute coordinates.

**The primary ImageNet test is pending.** Access to the original 5,000 ILSVRC images was unavailable. The [prespecified three-model rule](../../../../../project_code/src/experiments/rope/p4_offsets/PAPER.md), top-1 anchors and held-out head comparison remain unscored. The results here use the original binary Pets heads and a separate public sample for the spatial measurements.

![Segmentation, spatial similarity and row probe scores](controls.png)

## What changed

Ordinary recovery turns RoPE off in blocks 0–5 and back on in 6–11. In every head of 6–8 we changed how each patch distributes its remaining attention among patches. We kept the attention weight it gives the prefix token and the prefix token's own attention at their native values for that layer's input. Without offsets, patch choice uses unrotated query and key scores. We added a fixed bias for each signed row and column displacement, computed from each head's mean patch query and key on 512 Pets training images. These scores stay fixed across test images. Blocks 9–11 run normally.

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

Reversing signs increased SSDC on S and reg1-gap. On S this coincided with a large drop on Pets, which uses different, unshuffled images. Exact chance is 0.51% and row or column chance is 7.14%. Above-chance frozen readouts and the possibility of a changed representation preclude claiming that absolute position disappeared.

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
