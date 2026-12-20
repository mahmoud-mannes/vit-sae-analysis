# Can one threshold explain the difference?

This diagnostic follows the unexpectedly high ViT-B all-off score after
refitting. Keep the entire original head fixed. For each condition use only
the original 1,536 training images to choose a single foreground threshold.
Maximize pooled two-class mIoU on all valid training pixels after bilinear
upsampling. Sort scores and test every distinct split. If several splits
tie, take the first in increasing score order. Do not tune on the test set.

Measure normal, all off, starts 4, 5 and 6 and the two original six-head
restorations after start 6. Compare the fixed zero threshold, this fitted
threshold, and the separate ridge refit. Check the zero-threshold test
counts against the original run. There is no new spatial feature in the
threshold. A change with calibration shows how much the operating point
matters. The refit uses a different loss, so its test mIoU need not be best.
