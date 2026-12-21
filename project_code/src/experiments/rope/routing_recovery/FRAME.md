# Which signals localize a translated image?

Plan fixed before scoring the new conditions. This follows the earlier
Pets results and reuses their development images. Conclusions apply to
these checkpoints and readouts. The shared dense suite is separate.

## Localization

Use Naver B and S at 224. Keep two frozen ridge heads, one on CLS and
one on the mean patch vector, at the normalized input to block 11. Fit
on intact features only, with the existing training and validation
selection in LOCALIZATION.md. Targets are row then column. Use all
eight combinations from WINDOW.md in 6–8 with later blocks on. Repeat
through 11 so no later block can reintroduce rotations. Also run intact
inference. Report all arms. Compare patch choice alone against the two
CLS directions alone and against ordinary recovery. The CLS token itself
remains present. Use the original 768 test images for replication of
intact, recovery and all-off. Main test is the next specified disjoint
set of 768 images (indices 2688–3455 in the seeded Pet permutation).
These images were used for previous segmentation but not to fit heads.

Move the same thumbnail four patches along each axis without wrapping.
Report direction (half credit for ties within 0.0001), recovered signed
displacement, midpoint side accuracy, and absolute error in patches.
The threshold is fixed at 0.5. As a diagnostic only, fit one scalar
slope and intercept for each condition, readout and axis on the 192
development images, then evaluate on the 768 test images. Fit on the
two opposite placements for each axis. Compare to always predicting the
center. Test the same calibration on unseen positions closer to the
center and touching the edge. Side accuracy does not measure distance.

Score natural images with the original unmodified location head for
the mask centroid, plus a separately trained head for the midpoint
of the smallest axis-aligned rectangle containing all label-1 pixels.
Exclude masks without foreground from localization. Include the train
mean predictor. Report frozen binary segmentation on the same images.
Natural localization and template translation answer different questions.

## Patch choice

In every head after block 5, decompose the patch score difference induced
by rotations into three additive terms. Estimate one signed relative bias
from mean queries and keys on 512 training images. Average that bias over
all query/key pairs of equal squared Euclidean distance to isolate a radial
term. The remainder of the fixed bias is the direction-dependent term,
including anisotropy. The difference between the actual score change and
the fixed bias is the input-dependent residual. The original unrotated
content scores are always present. Vary all eight subsets while preserving
the rotated CLS weight and query. Verify exact reconstruction up to FP32
rounding. Compare task losses, localization and rescue. Also test the
fixed bias by itself with both CLS interactions unrotated.

## Frame and CLS

Separate the patch-to-CLS score C, the competing patch log normalizer Z,
the CLS query R and patch choice M. Test M+Z alone (only relative patch
scores rotate), C+R alone (only direct CLS interactions rotate), C alone
and Z alone. Use no wrap, masks or changes to the patch graph.

For the first 384 held-out images, place the same thumbnail at center,
one patch from center, or three patches from center (flush with either
edge). Compare paired locations on each axis. Move the virtual CLS origin
independently of the real image. For displacement d, set the CLS phase
to d to keep object-to-CLS offsets centered, or 2d to put the apparent
object on the opposite side. A centered thumbnail with CLS shifted by
−d supplies the virtual displacement alone. Include identical shifts of
all patch and CLS phases as a null control. Test true placements with
only patch-relative rotations and only direct CLS rotations. Repeat
the frame comparison on a second flat canvas filled with each image's
mean color. In each real pair the patch multiset is identical. With
no absolute phase reference and no patch indices in the readout,
a systematic response to real displacement requires sensitivity to
the finite patch layout. A virtual shift also changes the reference
for the background and cannot isolate a single anatomical landmark.

Report image-paired 95% percentile intervals with the earlier seeded
4,000 resamples. Average the two axes within each source for pooled
results, reporting each axis as well. Treat intervals as descriptive
and conditional on the fitted heads. No new hyperparameter selection
or test-time correction based on test labels.
