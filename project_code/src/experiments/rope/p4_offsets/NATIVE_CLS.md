# Native flips and late CLS reads

Fixed before scoring. Two distinct tests at 224 px. No refits of task heads, changes to the 5k order or selection of the best layer. Report each model and each axis.

## Frozen placement

Use the frozen suite at PR 12 commit 00b7219 on all 1,000 valid test sources in the suite order. Reproduce intact, off and from_6 with the shipped head hashes, using the suite's four-patch movement. Require tracking within 0.1 points of each reference. Verify the native attention reconstruction without edits to 0.1 points of intact.

In the intact model, reflect **all patch query and patch key phases** on one axis in blocks 6–8 for the conditional distribution over patches. Preserve native prefix attention in both directions, including the mass competing with the prefix. Do not move the values or the patches. Compare row and column reflections on both vertical and horizontal tracking. The earlier two-patch experiment has different heads, canvas geometry and overlapping sources. This is a protocol check, not an independent sample.

Primary readout is pooled tracking. Retain the suite gate on each intact axis (at least 25% and more than 3 SE above zero). Call the effect axis-specific on a model only if on **both** axes the corresponding flip costs more than 3 paired SE relative to intact and more than 3 paired SE relative to the other flip. A loss need not be a sign reversal. Show prefix readouts separately. Secondary checks repeat the fixed-table flips with all direct rotations off and the stored intact tables.

## ImageNet classification

Use Naver B with the original 5,000 validation images and disjoint calibration rows [5000,6024). Compare ordinary recovery A, impaired patch choice B and the block-8 rescue P (A patches, B CLS). Also report the intact model. Require unedited predictions to reproduce previous correctness bits, including P. For each source trajectory cache the patch inputs to blocks 9, 10 and 11. Replay a separate CLS path with those patches held fixed, so an edited CLS can influence its own later reads but cannot change patch processing. Check identity replay.

* Remove the rotary phase from the patch keys seen by CLS, preserving values and CLS self-attention logits. Also permute phases across patches while preserving key-value pairing. Retain the native CLS self logit in both cases. A joint permutation of whole rotated key-value pairs is an implementation control.
* Estimate the mean normalized patch input at each slot and layer with independently shuffled patch content on 768 calibration images. Subtract each slot's deviation from the global mean on the copy read by CLS, before key and value projections. Check keys alone, values alone and both. Cross both with phase removal.
* Also remove the subspace covering 99% of the centered slot means' energy after subtraction, alongside a same-rank random projection on top of subtraction. Apply both about the global mean. Fit exact, row and column linear probes anew in each condition on shuffled calibration inputs and report scores on the remaining 256 shuffled images. These probes check the residual input, before key rotation. Report maximum exact accuracy over the three sites against 2.04%. This check cannot exclude nonlinear information.

For each intervention report top-1 and the change in P minus B rescue compared with its original 35.00 points. Pair images across conditions. Report the share retained with 4,000 paired bootstrap draws, seed 4132. For a descriptive majority criterion require the lower 95% bound above 50% for the joint no-phase and mean-subtracted arm. Report actual magnitudes and residual probe scores alongside it. If the probe criterion fails, limit the interpretation to the specific intervention. Compare projection with its random control before attributing a loss to position. A large retained fraction can coexist with a real classification cost. Neither result establishes pure content, necessity of a linear code or the behavior of earlier CLS reads.
