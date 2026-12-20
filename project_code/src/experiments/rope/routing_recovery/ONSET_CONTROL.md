# Checks added after the first ViT-B results

Switching RoPE back on at block 5 beat the normal frozen-head score on Pets.
Starting at block 4 also beat normal, while starting at 6 fell below it.
Two things could complicate that comparison.

1. A head trained on the normal model may fit some feature distributions
   better than others. Repeat the same ridge fit for each condition on the
   same 1,536 trainval images with the same penalty and threshold. Score the
   same 3,669 test images. The main result remains the frozen-head comparison.
   Refitting asks how well a linear head can adapt to each condition.
2. The difference between starts 5 and 6 tells us what block 5 does when
   blocks 0–4 lack RoPE. Does it do the same thing when those earlier blocks
   have RoPE? Disable RoPE in block 5 alone to complete the four combinations.
   Compare (start 5 − start 6) with (normal − only block 5 off).
   Keep blocks 6–11 on throughout. This is an exploratory interaction in
   mIoU points, not evidence of a unique role for that block.

Use the downstream adapter to repeat the frozen segmentation measurements,
checking exact per-image counts before saving the refit results. All
intervals condition on the fits. Leave these added controls out of the
original switch-point and fixed-count lists.
