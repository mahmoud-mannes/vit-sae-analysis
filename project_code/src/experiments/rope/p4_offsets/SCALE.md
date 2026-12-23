# Does RoPE coordinate scaling explain frozen-head transfer at 448?

Decision fixed before scoring this follow-up. The baseline transfer loss is already known from [PR 14](https://github.com/mahmoud-mannes/vit-sae-analysis/pull/14). Use the suite and frozen Naver ViT-B heads at 8b0173ac051c34f8ced2d2a8b86e37c172422a3b. Score the same 1,000 valid Oxford Pets placement images in suite order. The object spans 8 of 14 patches at 224 and 16 of 28 at 448. It moves 4 or 8 patches, respectively. The primary outcome is the signed fraction of displacement followed by the **pooled 224 head** in percent, for vertical and horizontal moves separately.

## Intervention

At 448 keep the 28 × 28 input, pixels, patches, model weights, frequency bands, pooling, read site, heads and labels identical. Compare native timm coordinates (r,c) to (r/2,c/2), (r/2,c) and (r,c/2) by setting only RoPE's reference grid. Halving preserves the phase step for an equal fractional movement. It maps 0…27 to 0…13.5. This differs from aligning the last two endpoints. Apply scaling to all active layers including prefix interactions. Verify that the joint edit matches the native 14 × 14 phases at every even grid coordinate. Check axis order on the actual timm phases, including its xy convention.

Use the intact model first. Repeat native and joint scaling under recovery (rotations disabled in blocks 0–5). Include fresh 224 intact and recovery anchors. Use the same frozen 448 head on the same 448 features as a secondary check for a tradeoff. Also show CLS tracking. No retraining or selection by outcome.

## Reading

* Check both frozen heads against the published PR 14 native results, within 0.1 tracking points on each axis and readout. Require identical test rows and displacement, recovery hook cleanup and a bitwise return to the original features after the edits.
* For each axis compare 448 joint scaling to native 448, paired by image. Report 100 × (scaled − native 448) / (native 224 − native 448) when the original gap is positive. Count a majority of the transfer loss restored only when the lower 95% paired bound exceeds 50% and the gain exceeds 3 paired SE. Require both axes for a model-wide statement. Report signed ratios including overshoot. Inspect distance from the original reference as well.
* For axis specificity require scaling the corresponding axis alone to beat native and scaling the other axis alone by more than 3 paired SE on each axis. Report joint minus row-only minus column-only plus native to expose interactions.
* Use 4,000 paired image resamples with seed 4132. Inspect the 448 head and displacement error to distinguish improvement of a particular frozen readout from a general gain in localization. The primary claim is limited to this model, geometry and frozen heads.
