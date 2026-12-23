# Late CLS validation on Naver ViT-B

Fixed before scoring the follow-up. Use the same 224 px ImageNet validation order, frozen weights, 1,024 calibration images, shuffled fitting protocol, and four source trajectories as [PR 13](https://github.com/mahmoud-mannes/vit-sae-analysis/pull/13). Only the keys and values supplied to CLS in blocks 9–11 receive the edits. The CLS state evolves while each source's patch inputs are held fixed. Use top-1 in percentage points.

The primary comparison is on restored patches with impaired CLS (P), without rotary phases in the keys read by CLS. The previous targeted top-1 was 63.40, versus 67.88 with random directions. Reproduce all original correctness vectors for the relevant controls before interpreting new results. Also report impaired patches B, the P minus B gain, ordinary recovery and the intact trajectory. Repeat with the original rotations as a secondary check.

For each site let m be its array of per-slot means, g their average, and U the orthonormal directions covering 99% of centered mean energy. Let d = (x − m) U Uᵀ on the normalized patch inputs x.

| Arm | Input to K and V |
|---|---|
| Original | x |
| Means removed | x − m + g |
| Targeted | x − d − m + g |
| Within-slot | x − d |

The within-slot operation follows [Jiwon's P2 implementation](https://github.com/mahmoud-mannes/vit-sae-analysis/blob/314f1064783b87b297ecda9d10d129d6c1ad480c/project_code/src/experiments/rope/p2_erasure/p2_pilot.py). We retain the late CLS sites, basis, and fitting choices of PR 13. Repeat both projection arms with a same-rank QR basis. Use six independent seed sets, 4132 + 3i + j for draw i = 0 through 5 and layer index j = 0 through 2. Draw 0 reproduces PR 13. Reuse each basis across its paired arms. Check original per-layer ranks, original outcomes and the within-slot identity.

Report the original excess cost and the mean, sample SD and range across draws, breaking out the five fresh draws too. Pair each image with itself across arms and average over seeds before estimating image uncertainty. Give paired SE and 95% intervals from 4,000 whole-image bootstrap draws, seed 4132. These intervals condition on the six bases. Images, not image-seed pairs, are sampling units.

Report how much top-1 changes when restoring the slot means to the targeted projection, the cost of within-slot projection alone, and the same contrasts against matched random directions. A large within-slot cost means the projection can damage useful within-slot variation even with slot means intact. An additional gain from restoring means measures their contribution conditional on that projection. Avoid labeling the entire targeted versus random difference as position. Refit linear probes on the within-slot inputs with the original independent shuffles to check what remains readable.
