# Match the original SSDC protocol

The first sweep used the same independently shuffled 1,024 inputs as the
earlier six-head follow-up. Its normalized SSDC recovery at block 6 was
higher than in RB-0. To compare with the team's measurements, repeat SSDC
at the input to block 11 on the first 1,000 images of the pinned repack.
Use the same images, batches of 256 (last batch 232), token order, metric
and intervention in both runs.

- **RB-0 style.** One random permutation per batch with seed 20260908 and
  the same initial RNG draw as the data loader. Compare normal, all off and
  block 6 against the repository's RB-0 part A values, with a numerical
  tolerance of 0.0001 for each. These images were already used in RB-0.
- **Per image.** Draw a new random permutation for each image from the same
  starting RNG state. This changes how many independent permutations
  contribute to the mean cosine matrix.
- Repeat the two shuffle rules with seeds 20260909–11 for normal, all off,
  starts 5 and 6. Report each seed. Neither the repeated seeds nor the
  independent-shuffle scores are additional segmentation tests.

Compute SSDC after averaging cosine similarities, as in RB-0. Measure its
Spearman correlation with the fixed Pet mIoU scores across the same switch
and fixed-count settings as before. Do not mix scores from different shuffle
rules or treat the normalized ratio as a literal fraction of information.
This sensitivity check was added after inspecting the first sweep.
