# Second round after development

On the original 192 development images, ViT-S lost more mIoU when conditional patch routing was altered on the middle four rows than on four outer rows. Objects and backgrounds occupy different amounts of those regions. The test below is exploratory and follows that observation.

Use 384 more Oxford test images, positions 768 through 1151 of the same seeded permutation. Use the same frozen readouts. Take the middle 160 rows at 224. Position that strip flush with the top or bottom and fill the remaining 64 pixels with the input normalization mean or reflected pixels. Compare exactly the same annotated pixels in the first and last 32 rows of the strip across placements. Each strip end is measured once at the edge and once four patches in. Pool the two ends per original image. Check label counts are identical. Change only the row-dependent routing of patch queries in the scored two rows, keeping local CLS mass clean in the six RB-7 heads. Also repeat centered grid subtraction and its shuffled control across the grid. Compare each edit's change in mIoU at the edge and inside. Both padding rules change context, and neither removes all non-geometric differences.

On the unmodified extra images, compare symmetric two-patch virtual row shifts with shuffled and reverse controls in both windows. Positive shift costs in the shuffled comparison would favor an organized reference effect.

Separately compute SSDC and its same-column and same-row variants at the input to block 11 for the decomposition arms. Use fresh ImageNet repack rows 4536–5047 and independent random patch permutations. Report each half separately. This is an aggregate representation diagnostic. No inference from correlated patch pairs.
