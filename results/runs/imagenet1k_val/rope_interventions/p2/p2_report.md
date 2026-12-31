# P2 pilot

Rules, fixed before the run:

- Strength ladder, weakest first: mean_0.25, mean_0.5, mean_0.75, mean_1, meansub_0.5, meansub_0.9, meansub_0.99, meansub_0.999. mean_a subtracts a x c(p) at every site; meansub_e is the full mean edit followed by a projection off the top directions of c holding a share e of its energy.
- Leftover position of an arm = the held-out exact probe (chance 0.51%), maximum over the edited sites, under RPI with one permutation per image. The erasure criterion is leftover <= 4x chance (2.04%).
- Reading, at the first ladder step whose leftover meets the criterion. F = cost of removing position entirely. Every step has two bounds on the cost that is about position, both on the same images. Upper bound U of meansub_e = its cost minus what the random subspace adds over full mean removal (meanrand_e minus mean_1); damage to content in the removed directions still counts. Lower bound L of meansub_e = its cost minus the cost of within_e, i.e. what the slot means are worth. A mean step projects nothing out, so U = L = its cost. BARELY USED if U < 10% of F. USED if L >= 10% of F and L > 3 paired SE (at a mean step, RB-9's rule: its cost minus the cost of offset_a > 3 paired SE). UNDECIDED otherwise; CRITERION NOT REACHED if no step meets it.

## naver ViT-B: BARELY USED (at mean_0.75)

| step | leftover exact (max over sites) | at | sites over the criterion | N at the final output | top-1 | cost C | control cost | cost of within | upper bound | lower bound | rank (median) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intact | 30.47% | mlp4 |  | 1.00 | 84.64 | F = 45.80 |  |  |  |  |  |
| mean_0.25 | 12.85% | mlp2 | 15 | 1.12 | 84.38 | 0.26 ± 0.18 | 0.16 ± 0.13 |  | 0.26 ± 0.18 (0.6% of F) | 0.26 ± 0.18 (0.6% of F) |  |
| mean_0.5 | 5.15% | mlp2 | 5 | 1.12 | 84.28 | 0.36 ± 0.19 | 0.22 ± 0.15 |  | 0.36 ± 0.19 (0.8% of F) | 0.36 ± 0.19 (0.8% of F) |  |
| mean_0.75 | 1.95% | mlp3 | 0 | 1.10 | 84.28 | 0.36 ± 0.21 | 0.16 ± 0.15 |  | 0.36 ± 0.21 (0.8% of F) | 0.36 ± 0.21 (0.8% of F) |  |
| mean_1 | 1.28% | mlp2 | 0 | 1.09 | 84.22 | 0.42 ± 0.21 | 0.12 ± 0.15 |  | 0.42 ± 0.21 (0.9% of F) | 0.42 ± 0.21 (0.9% of F) |  |
| meansub_0.5 | 0.97% | mlp2 | 0 | 0.96 | 75.40 | 9.24 ± 0.50 | 0.80 ± 0.25 | 10.10 ± 0.51 | 8.86 ± 0.52 (19.3% of F) | -0.86 ± 0.30 (-1.9% of F) | 1 |
| meansub_0.9 | 0.84% | mlp3 | 0 | 0.87 | 8.60 | 76.04 ± 0.61 | 2.46 ± 0.33 | 79.50 ± 0.58 | 74.00 ± 0.66 (161.6% of F) | -3.46 ± 0.29 (-7.6% of F) | 3 |
| meansub_0.99 | 0.92% | mlp4 | 0 | 0.57 | 0.16 | 84.48 ± 0.51 | 8.94 ± 0.50 | 84.46 ± 0.51 | 75.96 ± 0.63 (165.9% of F) | 0.02 ± 0.07 (0.0% of F) | 7 |
| meansub_0.999 | 0.71% | b6 | 0 | -0.04 | 0.14 | 84.50 ± 0.51 | 66.32 ± 0.69 | 84.52 ± 0.51 | 18.60 ± 0.58 (40.6% of F) | -0.02 ± 0.07 (-0.0% of F) | 25 |

## naver ViT-S: BARELY USED (at mean_1)

| step | leftover exact (max over sites) | at | sites over the criterion | N at the final output | top-1 | cost C | control cost | cost of within | upper bound | lower bound | rank (median) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intact | 22.53% | mlp5 |  | 1.00 | 81.36 | F = 57.30 |  |  |  |  |  |
| mean_0.25 | 9.59% | mlp4 | 13 | 1.15 | 80.92 | 0.44 ± 0.20 | 0.12 ± 0.15 |  | 0.44 ± 0.20 (0.8% of F) | 0.44 ± 0.20 (0.8% of F) |  |
| mean_0.5 | 4.93% | mlp4 | 5 | 1.14 | 80.82 | 0.54 ± 0.21 | 0.10 ± 0.17 |  | 0.54 ± 0.21 (0.9% of F) | 0.54 ± 0.21 (0.9% of F) |  |
| mean_0.75 | 2.43% | mlp4 | 1 | 1.14 | 80.62 | 0.74 ± 0.23 | 0.22 ± 0.17 |  | 0.74 ± 0.23 (1.3% of F) | 0.74 ± 0.23 (1.3% of F) |  |
| mean_1 | 1.46% | mlp2 | 0 | 1.14 | 80.66 | 0.70 ± 0.23 | 0.24 ± 0.19 |  | 0.70 ± 0.23 (1.2% of F) | 0.70 ± 0.23 (1.2% of F) |  |
| meansub_0.5 | 0.76% | mlp4 | 0 | 1.21 | 1.02 | 80.34 ± 0.56 | 2.34 ± 0.36 | 80.16 ± 0.57 | 78.70 ± 0.61 (137.3% of F) | 0.18 ± 0.10 (0.3% of F) | 1 |
| meansub_0.9 | 0.78% | b5 | 0 | 0.91 | 0.34 | 81.02 ± 0.56 | 9.46 ± 0.53 | 81.14 ± 0.55 | 72.26 ± 0.67 (126.1% of F) | -0.12 ± 0.07 (-0.2% of F) | 3 |
| meansub_0.99 | 0.89% | mlp4 | 0 | 0.40 | 0.06 | 81.30 ± 0.55 | 76.04 ± 0.61 | 81.22 ± 0.55 | 5.96 ± 0.39 (10.4% of F) | 0.08 ± 0.06 (0.1% of F) | 6 |
| meansub_0.999 | 0.73% | mlp11 | 0 | 0.06 | 0.14 | 81.22 ± 0.55 | 81.24 ± 0.55 | 81.20 ± 0.55 | 0.68 ± 0.24 (1.2% of F) | 0.02 ± 0.02 (0.0% of F) | 11 |

## reg1-gap ViT-B: BARELY USED (at mean_1)

| step | leftover exact (max over sites) | at | sites over the criterion | N at the final output | top-1 | cost C | control cost | cost of within | upper bound | lower bound | rank (median) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intact | 32.74% | mlp4 |  | 1.00 | 83.88 | F = 54.38 |  |  |  |  |  |
| mean_0.25 | 20.24% | mlp1 | 13 | 1.04 | 83.86 | 0.02 ± 0.18 | 0.06 ± 0.14 |  | 0.02 ± 0.18 (0.0% of F) | 0.02 ± 0.18 (0.0% of F) |  |
| mean_0.5 | 12.57% | mlp1 | 8 | 1.03 | 83.70 | 0.18 ± 0.19 | 0.16 ± 0.14 |  | 0.18 ± 0.19 (0.3% of F) | 0.18 ± 0.19 (0.3% of F) |  |
| mean_0.75 | 4.19% | mlp1 | 3 | 1.02 | 83.50 | 0.38 ± 0.20 | 0.24 ± 0.14 |  | 0.38 ± 0.20 (0.7% of F) | 0.38 ± 0.20 (0.7% of F) |  |
| mean_1 | 1.97% | mlp1 | 0 | 1.02 | 83.62 | 0.26 ± 0.21 | 0.22 ± 0.16 |  | 0.26 ± 0.21 (0.5% of F) | 0.26 ± 0.21 (0.5% of F) |  |
| meansub_0.5 | 0.86% | b4 | 0 | 0.89 | 64.94 | 18.94 ± 0.65 | 0.92 ± 0.26 | 16.58 ± 0.62 | 18.28 ± 0.67 (33.6% of F) | 2.36 ± 0.40 (4.3% of F) | 2 |
| meansub_0.9 | 0.81% | mlp2 | 0 | 0.88 | 1.64 | 82.24 ± 0.55 | 2.14 ± 0.36 | 82.48 ± 0.54 | 80.36 ± 0.60 (147.8% of F) | -0.24 ± 0.19 (-0.4% of F) | 3 |
| meansub_0.99 | 0.87% | mlp3 | 0 | 0.39 | 0.06 | 83.82 ± 0.52 | 10.80 ± 0.54 | 83.80 ± 0.52 | 73.28 ± 0.66 (134.8% of F) | 0.02 ± 0.05 (0.0% of F) | 8 |
| meansub_0.999 | 0.78% | mlp3 | 0 | -0.20 | 0.08 | 83.80 ± 0.52 | 67.30 ± 0.69 | 83.76 ± 0.52 | 16.76 ± 0.57 (30.8% of F) | 0.04 ± 0.06 (0.1% of F) | 22 |

## hybrid ViT-B: BARELY USED (at mean_1)

| step | leftover exact (max over sites) | at | sites over the criterion | N at the final output | top-1 | cost C | control cost | cost of within | upper bound | lower bound | rank (median) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intact | 99.28% | b1 |  | 1.00 | 84.82 | F = 51.40 |  |  |  |  |  |
| mean_0.25 | 97.84% | b0 | 12 | 0.93 | 84.12 | 0.70 ± 0.21 | 0.20 ± 0.19 |  | 0.70 ± 0.21 (1.4% of F) | 0.70 ± 0.21 (1.4% of F) |  |
| mean_0.5 | 96.89% | b0 | 6 | 0.94 | 84.08 | 0.74 ± 0.21 | 0.20 ± 0.20 |  | 0.74 ± 0.21 (1.4% of F) | 0.74 ± 0.21 (1.4% of F) |  |
| mean_0.75 | 93.59% | b0 | 3 | 0.94 | 84.14 | 0.68 ± 0.22 | 0.28 ± 0.20 |  | 0.68 ± 0.22 (1.3% of F) | 0.68 ± 0.22 (1.3% of F) |  |
| mean_1 | 0.82% | mlp2 | 0 | 0.93 | 84.16 | 0.66 ± 0.22 | 0.28 ± 0.20 |  | 0.66 ± 0.22 (1.3% of F) | 0.66 ± 0.22 (1.3% of F) |  |
| meansub_0.5 | 0.79% | b3 | 0 | 0.76 | 63.66 | 21.16 ± 0.63 | 1.08 ± 0.26 | 19.06 ± 0.61 | 20.74 ± 0.65 (40.4% of F) | 2.10 ± 0.38 (4.1% of F) | 1 |
| meansub_0.9 | 0.76% | mlp3 | 0 | 0.73 | 2.72 | 82.10 ± 0.55 | 3.68 ± 0.37 | 83.02 ± 0.53 | 79.08 ± 0.61 (153.9% of F) | -0.92 ± 0.17 (-1.8% of F) | 4 |
| meansub_0.99 | 0.73% | mlp4 | 0 | 0.27 | 0.24 | 84.58 ± 0.51 | 18.24 ± 0.62 | 84.62 ± 0.51 | 67.00 ± 0.70 (130.4% of F) | -0.04 ± 0.03 (-0.1% of F) | 13 |
| meansub_0.999 | 0.74% | b8 | 0 | 0.23 | 0.12 | 84.70 ± 0.51 | 84.62 ± 0.51 | 84.70 ± 0.51 | 0.74 ± 0.23 (1.4% of F) | 0.00 ± 0.00 (0.0% of F) | 79 |

## DeiT-III ViT-B: USED (at mean_1)

| step | leftover exact (max over sites) | at | sites over the criterion | N at the final output | top-1 | cost C | control cost | cost of within | upper bound | lower bound | rank (median) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intact | 99.97% | b4 |  | 1.00 | 84.58 | F = 61.06 |  |  |  |  |  |
| mean_0.25 | 99.76% | b3 | 14 | -0.01 | 33.42 | 51.16 ± 0.74 | 14.86 ± 0.58 |  | 51.16 ± 0.74 (83.8% of F) | 51.16 ± 0.74 (83.8% of F) |  |
| mean_0.5 | 98.39% | b1 | 8 | 0.01 | 28.22 | 56.36 ± 0.72 | 16.04 ± 0.59 |  | 56.36 ± 0.72 (92.3% of F) | 56.36 ± 0.72 (92.3% of F) |  |
| mean_0.75 | 97.57% | b0 | 4 | 0.01 | 26.22 | 58.36 ± 0.72 | 15.20 ± 0.58 |  | 58.36 ± 0.72 (95.6% of F) | 58.36 ± 0.72 (95.6% of F) |  |
| mean_1 | 0.68% | b1 | 0 | 0.01 | 26.92 | 57.66 ± 0.72 | 14.78 ± 0.57 |  | 57.66 ± 0.72 (94.4% of F) | 57.66 ± 0.72 (94.4% of F) |  |
| meansub_0.5 | 0.71% | b1 | 0 | 0.02 | 0.18 | 84.40 ± 0.51 | 72.44 ± 0.65 | 83.96 ± 0.52 | 69.62 ± 0.70 (114.0% of F) | 0.44 ± 0.12 (0.7% of F) | 7 |
| meansub_0.9 | 0.68% | mlp4 | 0 | 0.02 | 0.14 | 84.44 ± 0.52 | 84.10 ± 0.52 | 84.52 ± 0.51 | 58.00 ± 0.73 (95.0% of F) | -0.08 ± 0.06 (-0.1% of F) | 22 |
| meansub_0.99 | 0.64% | mlp1 | 0 | 0.03 | 0.04 | 84.54 ± 0.51 | 84.44 ± 0.52 | 84.46 ± 0.52 | 57.76 ± 0.73 (94.6% of F) | 0.08 ± 0.06 (0.1% of F) | 83 |
| meansub_0.999 | 0.67% | mlp1 | 0 | 0.02 | 0.12 | 84.46 ± 0.51 | 84.44 ± 0.52 | 84.46 ± 0.52 | 57.68 ± 0.73 (94.5% of F) | 0.00 ± 0.07 (0.0% of F) | 153 |

## supervised ViT-B: USED (at mean_1)

| step | leftover exact (max over sites) | at | sites over the criterion | N at the final output | top-1 | cost C | control cost | cost of within | upper bound | lower bound | rank (median) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intact | 100.00% | mlp1 |  | 1.00 | 81.16 | F = 57.04 |  |  |  |  |  |
| mean_0.25 | 99.78% | b1 | 11 |  | 63.28 | 17.88 ± 0.64 | 2.52 ± 0.38 |  | 17.88 ± 0.64 (31.3% of F) | 17.88 ± 0.64 (31.3% of F) |  |
| mean_0.5 | 98.69% | b0 | 5 |  | 34.36 | 46.80 ± 0.75 | 8.46 ± 0.51 |  | 46.80 ± 0.75 (82.0% of F) | 46.80 ± 0.75 (82.0% of F) |  |
| mean_0.75 | 97.44% | b0 | 2 |  | 29.64 | 51.52 ± 0.75 | 13.36 ± 0.58 |  | 51.52 ± 0.75 (90.3% of F) | 51.52 ± 0.75 (90.3% of F) |  |
| mean_1 | 1.14% | b7 | 0 |  | 28.16 | 53.00 ± 0.75 | 15.72 ± 0.61 |  | 53.00 ± 0.75 (92.9% of F) | 53.00 ± 0.75 (92.9% of F) |  |
| meansub_0.5 | 0.67% | b7 | 0 |  | 0.18 | 80.98 ± 0.56 | 66.84 ± 0.69 | 80.86 ± 0.56 | 67.14 ± 0.74 (117.7% of F) | 0.12 ± 0.09 (0.2% of F) | 16 |
| meansub_0.9 | 0.64% | mlp10 | 0 |  | 0.12 | 81.04 ± 0.55 | 80.82 ± 0.56 | 81.06 ± 0.55 | 53.22 ± 0.75 (93.3% of F) | -0.02 ± 0.07 (-0.0% of F) | 52 |
| meansub_0.99 | 0.65% | mlp0 | 0 |  | 0.06 | 81.10 ± 0.55 | 80.94 ± 0.56 | 81.06 ± 0.56 | 53.16 ± 0.75 (93.2% of F) | 0.04 ± 0.06 (0.1% of F) | 79 |
| meansub_0.999 | 0.66% | mlp4 | 0 |  | 0.10 | 81.06 ± 0.56 | 80.96 ± 0.56 | 81.16 ± 0.55 | 53.10 ± 0.75 (93.1% of F) | -0.10 ± 0.04 (-0.2% of F) | 154 |

## AugReg ViT-B: USED (at mean_1)

| step | leftover exact (max over sites) | at | sites over the criterion | N at the final output | top-1 | cost C | control cost | cost of within | upper bound | lower bound | rank (median) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intact | 100.00% | mlp0 |  | 1.00 | 80.14 | F = 50.92 |  |  |  |  |  |
| mean_0.25 | 99.94% | mlp0 | 18 | -0.32 | 58.86 | 21.28 ± 0.64 | 4.26 ± 0.38 |  | 21.28 ± 0.64 (41.8% of F) | 21.28 ± 0.64 (41.8% of F) |  |
| mean_0.5 | 99.63% | b0 | 5 | 0.02 | 38.48 | 41.66 ± 0.73 | 7.46 ± 0.45 |  | 41.66 ± 0.73 (81.8% of F) | 41.66 ± 0.73 (81.8% of F) |  |
| mean_0.75 | 98.44% | b0 | 2 | 0.08 | 32.26 | 47.88 ± 0.74 | 8.90 ± 0.48 |  | 47.88 ± 0.74 (94.0% of F) | 47.88 ± 0.74 (94.0% of F) |  |
| mean_1 | 0.67% | mlp4 | 0 | -0.00 | 31.64 | 48.50 ± 0.74 | 8.16 ± 0.48 |  | 48.50 ± 0.74 (95.2% of F) | 48.50 ± 0.74 (95.2% of F) |  |
| meansub_0.5 | 0.66% | b1 | 0 | -0.08 | 0.12 | 80.02 ± 0.57 | 58.20 ± 0.72 | 79.90 ± 0.57 | 70.32 ± 0.71 (138.1% of F) | 0.12 ± 0.06 (0.2% of F) | 13 |
| meansub_0.9 | 0.65% | b9 | 0 | -0.08 | 0.14 | 80.00 ± 0.57 | 75.94 ± 0.61 | 80.06 ± 0.57 | 52.56 ± 0.75 (103.2% of F) | -0.06 ± 0.07 (-0.1% of F) | 34 |
| meansub_0.99 | 0.62% | b0 | 0 | -0.02 | 0.04 | 80.10 ± 0.57 | 79.92 ± 0.57 | 80.06 ± 0.57 | 48.68 ± 0.74 (95.6% of F) | 0.04 ± 0.05 (0.1% of F) | 124 |
| meansub_0.999 | 0.64% | b11 | 0 | -0.03 | 0.08 | 80.06 ± 0.57 | 80.02 ± 0.57 | 80.08 ± 0.57 | 48.54 ± 0.74 (95.3% of F) | -0.02 ± 0.05 (-0.0% of F) | 179 |

## SAM ViT-B: USED (at mean_1)

| step | leftover exact (max over sites) | at | sites over the criterion | N at the final output | top-1 | cost C | control cost | cost of within | upper bound | lower bound | rank (median) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| intact | 100.00% | mlp3 |  | 1.00 | 81.24 | F = 42.10 |  |  |  |  |  |
| mean_0.25 | 99.99% | b0 | 13 | 0.60 | 65.52 | 15.72 ± 0.57 | 1.20 ± 0.25 |  | 15.72 ± 0.57 (37.3% of F) | 15.72 ± 0.57 (37.3% of F) |  |
| mean_0.5 | 100.00% | b0 | 5 | 0.24 | 47.42 | 33.82 ± 0.71 | 3.64 ± 0.35 |  | 33.82 ± 0.71 (80.3% of F) | 33.82 ± 0.71 (80.3% of F) |  |
| mean_0.75 | 99.99% | b0 | 3 | 0.02 | 44.18 | 37.06 ± 0.72 | 4.62 ± 0.39 |  | 37.06 ± 0.72 (88.0% of F) | 37.06 ± 0.72 (88.0% of F) |  |
| mean_1 | 0.67% | mlp4 | 0 | 0.00 | 44.02 | 37.22 ± 0.72 | 5.16 ± 0.40 |  | 37.22 ± 0.72 (88.4% of F) | 37.22 ± 0.72 (88.4% of F) |  |
| meansub_0.5 | 0.69% | b3 | 0 | 0.04 | 0.26 | 80.98 ± 0.56 | 43.40 ± 0.73 | 80.62 ± 0.56 | 74.80 ± 0.69 (177.7% of F) | 0.36 ± 0.11 (0.9% of F) | 13 |
| meansub_0.9 | 0.64% | mlp9 | 0 | 0.04 | 0.24 | 81.00 ± 0.56 | 58.24 ± 0.72 | 81.10 ± 0.55 | 59.98 ± 0.77 (142.5% of F) | -0.10 ± 0.09 (-0.2% of F) | 50 |
| meansub_0.99 | 0.61% | mlp5 | 0 | 0.04 | 0.16 | 81.08 ± 0.56 | 76.36 ± 0.61 | 81.08 ± 0.56 | 41.94 ± 0.75 (99.6% of F) | 0.00 ± 0.00 (0.0% of F) | 102 |
| meansub_0.999 | 0.64% | mlp0 | 0 | 0.04 | 0.08 | 81.16 ± 0.56 | 79.32 ± 0.58 | 81.10 ± 0.56 | 39.06 ± 0.74 (92.8% of F) | 0.06 ± 0.07 (0.1% of F) | 156 |

Checks in this session: 66 passed, 0 failed.
