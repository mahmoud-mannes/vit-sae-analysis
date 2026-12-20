# Can rescaling one relative term improve the intact model?

This test follows the 320 and 448 recovery results in SCALE.md. On those images scaling the fixed relative bias in image units beat leaving it in patch units. That comparison had already removed part of the model. Here the reference is a normal pretrained network. Freeze this contrast before evaluating high-resolution performance on the second set.

Use the 768 Oxford and 1,024 ImageNet repack examples from DISTANCE.md, disjoint from the sample that prompted this test. They have been used at 224. Reuse the same segmentation head at every size. Keep mask evaluation at 224. For classification set only the input size in the checkpoint preprocessing configuration. Upscaling a 256-pixel repack tests a change to the input grid at limited source resolution. It does not measure the benefit of high-resolution source detail.

In each selected head with the original rotations on, add the interpolated bias minus its native counterpart to the conditional patch logits. Preserve the original local CLS weight, all other terms in the patch scores and all values. The frozen mean queries and keys still come from the 600 shuffled recovery training inputs at 224. Use them unchanged in both windows. Relative biases coincide at 224. Check that a zero correction reconstructs the native forward, and score a control with the correction's sign reversed.

The main outcome is corrected minus unedited pooled mIoU at 448 with early RoPE intact. Report both models, top-1, the reversed sign, 320, and the recovery window alongside it. Use 4,000 paired whole-image resamples. Intervals describe image variation for these checkpoints and fixed heads. A change here need not imply a general improvement in resolution extrapolation.
