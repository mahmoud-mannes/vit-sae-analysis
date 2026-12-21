# Follow-up on readout dependence

After seeing the frozen and recalibrated ViT-B scores for the original
attention terms, test whether another linear readout can use the features
better. This is a descriptive follow-up. A refit can measure accessible
information even when the original mapping no longer works.

Keep the training images, four placements at ±2 and the original ridge
selection on development fixed. Refit separate heads for ordinary
recovery, no RoPE, patch choice only, the two other decisions only,
patch-to-CLS mass alone, CLS query alone, relative patch scores alone,
direct CLS scores alone, the fixed relative bias, and the input-dependent
residual. The intact arm already has a matching head. Use the same
768 source images for the test at ±2. On the first 384 also score ±1
and ±3 using the same heads, plus a centered thumbnail. No re-fitting
at the new placements. Compare both the side and the actual predicted
distance from center. The new placements help distinguish two-class
sorting from accurate localization. For errors at the center use only
absolute error. All test canvases for this additional check use the
original neutral background.

As a check that an image's patch order cannot leak directly into the
pooled readout, verify negligible response when no rotations are active.
Report the point estimates and paired uncertainty. Do not conclude
that the backbone needs every coordinate that can be decoded this way.
