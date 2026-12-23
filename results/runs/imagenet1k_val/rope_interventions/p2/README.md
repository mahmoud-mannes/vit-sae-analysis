# P2: erasure ladder, results

Eight ImageNet classifiers. What each step does and how it is read: [the script's README](../../../../../project_code/src/experiments/rope/p2_erasure/README.md).

Full mean removal (`mean_1`), the first step where all eight are under the 2.04% criterion:

| Model | Exact probe, worst site | Top-1 lost | Share of F | Reading |
| --- | --- | --- | --- | --- |
| naver ViT-B | 1.28% | 0.42 ± 0.21 | 0.9% | barely used |
| naver ViT-S | 1.46% | 0.70 ± 0.23 | 1.2% | barely used |
| reg1-gap ViT-B | 1.97% | 0.26 ± 0.21 | 0.5% | barely used |
| RoPE+APE ViT-B | 0.82% | 0.66 ± 0.22 | 1.3% | barely used |
| DeiT-III ViT-B | 0.68% | 57.66 ± 0.72 | 94.4% | used |
| supervised ViT-B | 1.14% | 53.00 ± 0.75 | 92.9% | used |
| AugReg ViT-B | 0.67% | 48.50 ± 0.74 | 95.2% | used |
| SAM ViT-B | 0.67% | 37.22 ± 0.72 | 88.4% | used |

F is the top-1 lost without any position. Errors are paired over 5,000 images. naver ViT-B is already under the criterion at `mean_0.75` (1.95%, 0.36 ± 0.21 lost), so that is where `p2_report.md` reads it.

- In the four models with RoPE, the worst row and column probes at `mean_1` are 8.7 to 12.4% (chance 7.1%). The reading is about the exact position a linear probe can find.
- reg1-gap is only just under the criterion.
- The `meansub` steps also cost the RoPE models a lot, but `within`, which keeps the slot means, costs about the same. That cost is not evidence for position.

## Files

- `p2_report.md`, `p2_ladder.csv`: every step for all eight models, rebuilt from the files below.
- `p2_<model>.json`, `p2_perimage_<model>.npz`: SSDC, probes and top-1 of every arm, and which images were right.
- `p2_gate_report.csv`, `p2_gates_session_*.json`: 1,182 checks over five sessions, none failed.

DeiT-III and naver ViT-B are the pilot of 22 December, the other six ran on the 23rd. From the second session of the 23rd on, the fits continue from block to block instead of restarting from the images. That version is not in the repo yet. It repeated RB-9's fits exactly, see `the faster fit repeats RB-9's` in the checks. The fit files (about 30 MB each) are not included.
