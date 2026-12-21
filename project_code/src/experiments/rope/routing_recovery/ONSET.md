# Does turning RoPE back on help segmentation?

We previously called one six-head edit “none”. That edit still uses RoPE. This
experiment compares the untouched network with a network that has no RoPE in
any head of any block, and with models where we switch it back on partway.

## Comparisons fixed before running

- Use both Naver 224 checkpoints. The main question is how far ViT-B moves
  from all-off toward normal on Oxford-IIIT Pet when RoPE returns at block 5
  or 6. We count from zero. Block 5 is the suggested check and block 6 is
  the setting in the earlier experiments. Include block 4 (the fifth block).
- Use all 3,669 test images. Also report the original 768, the later distance
  and gate subsets and the remaining 981 separately. The full set includes
  the earlier subsets. Use the original binary linear head fit once per
  checkpoint on 1,536 unedited trainval images. No refitting per condition.
  Pool both classes' pixel counts before computing mIoU. Ignore trimap 3.
  Use 4,000 paired whole-image bootstrap draws with seed 4132. Intervals are
  conditional on this head and these checkpoints. Report the fraction
  (resumed − off) / (normal − off) without clipping.
- Try all switch points. Compare SSDC and mIoU within checkpoint by Spearman
  rank across the 12 distinct settings visible at the dense tap (normal,
  starts 1 through 10, off). Also show starts 1 through 10 without endpoints.
  A first active block of 11 must agree with off at the dense tap, since we
  read the normalized patch stream entering block 11. It can affect top-1.
- A later switch gives the network fewer rotations. To separate timing from
  count, also slide five consecutive active blocks across blocks 0–10,
  keeping block 11 active. The last window equals the original start at 6.
  These seven settings are a second descriptive rank comparison. The schedules
  are related interventions on one network. Treat neither comparison as an
  independent sample of models or as a test of mediation.
- For context, repeat the original row edit with neither component restored,
  patch mixing restored or the patch's CLS share restored. Run each with
  normal early blocks and with a start at 6. Exclude these from both sweeps.

## Measurements

All blocks execute on every image. Turn off rotation by passing no phase table
to the chosen blocks. Keep the original timm attention and all learned weights
for the main comparisons. Check the untouched model against the original
forward path and the start-at-6 path against the original recovery code.

Use ordinary images for Pets and top-1. Top-1 uses repack rows [7072,8096),
a 1,024-image subset, not full ImageNet validation. Measure SSDC on the
independently shuffled patches of repack rows [8096,9120), seed 781599.
Correlate negative Manhattan distances with pairwise cosine similarities
averaged over images, and also record four disjoint 256-image estimates.
On those same shuffled inputs score the fixed linear coordinate classifiers
trained on the normal model (rows [6072,6672), validation [6672,6872), seed 0
as in coords.py). No image from the Pets test set trains a readout.
SSDC and the coordinate scores describe the representation. Neither alone
demonstrates how the model uses it. Segmentation slots still have their
original locations when RoPE is off.

The test order follows seed 11297 in pets.py. The verified combined ZIP has
SHA-256 fb87a947a3af6521c80b5fb52576863cb9735664cb006a05d81c8f159d0082fb.
