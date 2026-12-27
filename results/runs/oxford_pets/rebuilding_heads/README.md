# Do the rebuilding heads matter on dense tasks?

RB-0, RB-3 and RB-7 tested the heads that rebuild position after early RoPE is removed, with top-1 as the outcome. Here the same heads and the same 48 random sets are scored on Oxford Pets, ADE20K and placement, at 224 px. The design and the reading rules were fixed before the run and are in [the suite's README](../../../../project_code/src/dense_prediction/README.md).

**The result carries over to segmentation, and does not to following a move.** By the rules, it partly carries over on all three models.

- Switching off the six top SSDC heads costs more mIoU than at least 46 of the 48 random sets, on both datasets and all three models.
- It does not cost clearly more row or column tracking than random sets do. Those sets already take away a lot of tracking, so the loss is large but not specific to the six.

Rotations are off in blocks 0–5 in every arm ("during recovery"). A cost is the extra loss from also switching rotations off in the named heads, in points, ± one standard error over images.

## Six rebuilding heads

| Model | Measure | During recovery | Cost of the six | Random sets, mean | Random sets, max | Sets that cost less | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RoPE-B (naver) | Pets mIoU | 91.6 | 4.95 ± 0.13 | 1.59 | 4.15 | 48 of 48 | holds |
| RoPE-B (naver) | ADE20K mIoU | 15.7 | 3.66 ± 0.19 | 1.90 | 3.39 | 48 of 48 | holds |
| RoPE-B (naver) | Rows followed, % | 85.5 | 28.70 ± 0.53 | 17.17 | 32.11 | 43 of 48 | does not hold |
| RoPE-B (naver) | Columns followed, % | 32.9 | 6.32 ± 0.32 | 6.69 | 15.25 | 26 of 48 | does not hold |
| RoPE-S (naver) | Pets mIoU | 80.2 | 11.71 ± 0.21 | 4.12 | 12.27 | 46 of 48 | holds at 95% |
| RoPE-S (naver) | ADE20K mIoU | 8.6 | 3.21 ± 0.17 | 1.83 | 3.21 | 48 of 48 | holds |
| RoPE-S (naver) | Rows followed, % | 75.9 | 32.00 ± 0.51 | 20.56 | 44.73 | 41 of 48 | does not hold |
| RoPE-S (naver) | Columns followed, % | 10.7 | 3.70 ± 0.27 | 2.14 | 4.05 | 43 of 48 | not usable |
| RoPE-B (reg1-gap) | Pets mIoU | 76.8 | 11.41 ± 0.19 | 3.83 | 9.53 | 48 of 48 | holds |
| RoPE-B (reg1-gap) | ADE20K mIoU | 9.6 | 2.52 ± 0.13 | 0.71 | 2.62 | 47 of 48 | holds at 95% |
| RoPE-B (reg1-gap) | Rows followed, % | 92.7 | 45.18 ± 0.26 | 21.67 | 54.34 | 44 of 48 | does not hold |
| RoPE-B (reg1-gap) | Columns followed, % | 81.2 | 42.63 ± 0.41 | 25.27 | 55.21 | 42 of 48 | does not hold |

"Holds" means that the six cost more than all 48 sets, "holds at 95%" more than at least 46. Columns on ViT-S are not usable, because the model follows only 10.7% of a column move during recovery.

## Single heads

Spearman correlation over all heads in blocks 6–10. In brackets, the mean correlation within blocks and its p value from 10,000 shuffles inside blocks.

| Model | Measure | Against SSDC cost | Tracks SSDC | Against top-1 cost | Named head, rank |
| --- | --- | --- | --- | --- | --- |
| RoPE-B (naver) | Pets mIoU | 0.43 (0.14, p = 0.3118) | no | 0.62 (0.42, p = 0.0010) | 6.6: 2 of 60 |
| RoPE-B (naver) | ADE20K mIoU | 0.59 (0.46, p = 0.0006) | yes | 0.74 (0.48, p = 0.0004) | 6.6: 2 of 60 |
| RoPE-B (naver) | Rows followed, % | 0.05 (-0.02, p = 0.9095) | no | 0.08 (-0.03, p = 0.8433) | 6.6: 4 of 60 |
| RoPE-B (naver) | Columns followed, % | -0.01 (0.01, p = 0.9205) | no | -0.11 (-0.09, p = 0.4914) | 6.6: 10 of 60 |
| RoPE-S (naver) | Pets mIoU | 0.37 (0.44, p = 0.0282) | yes | 0.55 (0.55, p = 0.0042) | 7.4: 1 of 30 |
| RoPE-S (naver) | ADE20K mIoU | 0.50 (0.59, p = 0.0027) | yes | 0.71 (0.78, p = 0.0001) | 7.4: 3 of 30 |
| RoPE-S (naver) | Rows followed, % | 0.21 (0.17, p = 0.4261) | no | 0.49 (0.46, p = 0.0211) | 7.4: 1 of 30 |
| RoPE-S (naver) | Columns followed, % | 0.12 (0.09, p = 0.6953) | not usable | 0.16 (0.21, p = 0.3164) | 7.4: 26 of 30 |
| RoPE-B (reg1-gap) | Pets mIoU | 0.64 (0.54, p = 0.0001) | yes | 0.65 (0.70, p = 0.0001) | 6.9: 2 of 60 |
| RoPE-B (reg1-gap) | ADE20K mIoU | 0.59 (0.44, p = 0.0008) | yes | 0.71 (0.51, p = 0.0002) | 6.9: 1 of 60 |
| RoPE-B (reg1-gap) | Rows followed, % | 0.34 (0.35, p = 0.0094) | yes | 0.39 (0.46, p = 0.0006) | 6.9: 2 of 60 |
| RoPE-B (reg1-gap) | Columns followed, % | 0.17 (0.20, p = 0.1363) | no | 0.27 (0.32, p = 0.0179) | 6.9: 9 of 60 |

- **ADE20K agrees with SSDC on all three models, Pets on two.** On naver ViT-B, Pets agrees over all heads but not within blocks (0.14, p = 0.31).
- **Tracking mostly does not agree with SSDC.** Only the rows on reg1-gap do.
- On segmentation, the top-1 cost of a head predicts its cost better than its SSDC cost does. It is ahead in all six cases, but on Pets with reg1-gap the two are level (0.65 and 0.64).
- The named heads of Section 4.5 are among the three costliest for segmentation on every model. For rows this holds on ViT-S and reg1-gap, and (6,6) on ViT-B is fourth. For columns it holds nowhere.

## Row and column heads

Share of the tracking that each head labelled in RB-2 takes away on its own.

| Model | Head | RB-2 label | Row tracking lost | Column tracking lost | Own axis minus other | Keeps its axis |
| --- | --- | --- | --- | --- | --- | --- |
| RoPE-B (naver) | 6.1 | row | 2.7% | 3.4% | -0.7 ± 0.4 | no |
| RoPE-B (naver) | 6.3 | row | 8.7% | 12.1% | -3.4 ± 0.5 | no |
| RoPE-B (naver) | 6.4 | column | -3.0% | 16.4% | 19.4 ± 0.7 | yes |
| RoPE-B (naver) | 6.6 | row | 9.6% | 4.6% | 5.0 ± 0.4 | yes |
| RoPE-B (naver) | 7.2 | row | 15.3% | -0.2% | 15.5 ± 0.4 | yes |
| RoPE-B (reg1-gap) | 6.2 | column | 7.9% | 12.5% | 4.5 ± 0.2 | yes |
| RoPE-B (reg1-gap) | 6.3 | column | 14.6% | 35.0% | 20.5 ± 0.2 | yes |
| RoPE-B (reg1-gap) | 6.7 | row | -0.7% | -1.2% | 0.5 ± 0.1 | yes |
| RoPE-B (reg1-gap) | 6.9 | row | 16.9% | 6.3% | 10.6 ± 0.2 | yes |
| RoPE-B (reg1-gap) | 6.10 | column | 0.1% | 2.2% | 2.1 ± 0.1 | yes |
| RoPE-B (reg1-gap) | 7.7 | row | 18.7% | 3.8% | 14.9 ± 0.1 | yes |

Nine of eleven heads keep their axis. (6,7) on reg1-gap passes the rule but takes away no tracking at all, so it says nothing. The two that fail are both row heads on naver ViT-B. ViT-S has no reading, because its columns are not usable.

## With one shuffle per image

This was added after the run and has no verdict. The SSDC costs above come from RB-0, with one shuffle per batch. These use the [per-image scans](../../imagenet1k_val/ssdc_rpi_rules/README.md).

| Model | Top six shared with RB-7 | Pets mIoU | ADE20K mIoU | Rows followed, % | Columns followed, % |
| --- | --- | --- | --- | --- | --- |
| RoPE-B (naver) | 5 of 6 | 0.42 (0.23, p = 0.0884) | 0.47 (0.29, p = 0.0364) | 0.00 (0.08, p = 0.5755) | -0.20 (-0.09, p = 0.4908) |
| RoPE-S (naver) | 5 of 6 | 0.34 (0.38, p = 0.0566) | 0.47 (0.58, p = 0.0033) | 0.14 (0.14, p = 0.4981) | 0.08 (0.01, p = 1.0000) |
| RoPE-B (reg1-gap) | 5 of 6 | 0.63 (0.49, p = 0.0002) | 0.51 (0.35, p = 0.0117) | 0.30 (0.23, p = 0.0859) | 0.14 (0.09, p = 0.4984) |

Five of the six top heads stay the same on every model. The correlations get weaker. ADE20K still agrees on all three models, but Pets on ViT-S (p = 0.057) and the rows on reg1-gap (p = 0.086) fall short of p < 0.05 within blocks, so no tracking measure agrees with per-image SSDC.

## What this does and does not say

- As a group, the heads that raise SSDC also matter for segmentation, so the top-1 result is not special to classification.
- SSDC does not pick out the heads that carry a move. We should not write that these six heads rebuild the position that dense tasks read.
- Segmentation can lose mIoU for other reasons than position. Pets needs little of it, and ADE20K scores during recovery are low (8.6 to 15.7 mIoU).
- Tracking uses heads trained under recovery, and mIoU uses the frozen ones. With recovery heads, Pets still holds on ViT-B and at 95% on reg1-gap, and misses by one set on ViT-S (45 of 48).
- Three checkpoints, 224 px, one split per dataset.

## Checks

All 18 checks pass. The window repeats our earlier runs on 11 values per model with no gap, the short path gives the same features as the full forward pass, all heads of block 6 together equal the block switched off, and nothing moves without rotations. The heads trained under recovery equal the ones of the 224 px runs. Pets and placement scores and costs were recomputed from the per-image arrays with no gap.

## Files

- `<model>_heads.json`: every arm, its scores and costs, the readings and the checks.
- `<model>_heads_from_6.npz`: the heads trained under recovery.

The per-image arrays are too large for the repo. `run_heads.py --read` needs them.

```bash
cd project_code/src
python -m dense_prediction.tables ../../results/runs/oxford_pets/rebuilding_heads   # prints the first three tables
```
