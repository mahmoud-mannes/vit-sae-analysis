# Is a content-independent relative bias sufficient?

This exploratory follow-up was planned after seeing the new probe contrast and before seeing the distance-factor results. The question is whether a generic offset preference in the row-rotation term can account for the advantage of patch mixing. We are changing only the row-dependent contribution to patch logits. Content remains available in the other logits and in the values.

For every RB-7 head, estimate one fixed query mean and key mean over all patch tokens and 600 independent shuffled training images (rows 6072–6671). Use clean incoming states during recovery and take the means after Q and K normalization, before rotation. Freeze these statistics. Let D(q,k) be the patch score with row rotation minus the patch score without it. All column rotations stay intact. Expand by bilinearity around the two means. The four terms are

1. D(mean q, mean k), a content-independent function of signed vertical separation.
2. D(q − mean q, mean k), conditioned on the query.
3. D(mean q, k − mean k), conditioned on the key.
4. D(q − mean q, k − mean k), a joint term.

Start with row-disabled patch scores, restore subsets of the four terms, and recompute the conditional patch mixture. Keep the local CLS gate clean. Check that restoring all terms recovers clean attention, zero terms recovers CZ, and the mean term depends only on signed row distance. For the mean term alone, compare the even component (absolute row separation only), odd component (direction only), and a fixed shuffle of nonzero absolute separations that preserves sign and leaves equal rows alone.

Evaluate on the distance study's fresh task sets and the same shuffled probe transfer images. These are follow-ups on those samples. The primary exploratory contrasts are the mean-only gain over CZ, the remaining gap from mean-only to unedited recovery, and the loss after removing only the mean term from clean attention. Inspect all 16 subsets. Average marginal effects over all 24 restoration orders as a descriptive decomposition. Recompute pooled mIoU inside each paired bootstrap draw. An offset preference can interact with the finite image boundary and does not by itself show that the model uses absolute coordinates.
