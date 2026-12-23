# Changing only RoPE scaling restores more vertical than horizontal tracking

On 1,000 Oxford Pets placements, halving the RoPE coordinates at 448 px restored **91.94% of the vertical transfer gap** and **47.36% of the horizontal gap** for Naver ViT-B's frozen 224 pooled head. The [prespecified majority criterion](../../../../project_code/src/experiments/rope/p4_offsets/SCALE.md) passed vertically and failed horizontally. Both axes passed the separate test of whether scaling the matching axis helps more than scaling the other axis.

![Movement tracked by two frozen heads on the same 448 px inputs at four RoPE coordinate settings](tracking.png)

## Same images, different readouts

Tracking is the predicted displacement as a percentage of the true move. The image, model, token count and two frozen readouts stay fixed across rows. Only the coordinate scale used for rotations changes. The head names refer to the resolution at which the heads were trained.

| 448 px input | 224 head vertical | 224 head horizontal | 448 head vertical | 448 head horizontal |
|---|---:|---:|---:|---:|
| Native 28 × 28 coordinates | 31.88 | 26.66 | 93.88 | 73.71 |
| Row coordinate halved | 88.89 | 23.70 | 40.46 | 54.64 |
| Column coordinate halved | 30.18 | 48.19 | 81.14 | 27.54 |
| Both halved | 83.08 | 49.33 | 28.77 | 16.08 |

The 224 head followed 87.57% vertically and 74.54% horizontally on native **224 px** inputs. On 448 px inputs it usually identified the direction even without scaling. Its direction scores were 98.65% and 97.20%, with half credit for negligible movement. The main failure on these pairs was underestimating the distance.

* **Vertical.** Joint scaling gained 51.21 points [50.17, 52.25], recovering 91.94% [91.00, 92.94] of the original gap. Row-only scaling beat column-only by 58.71 ± 0.59 points.
* **Horizontal.** Joint scaling gained 22.68 points [21.64, 23.68], recovering 47.36% [45.89, 48.80]. Column-only scaling beat row-only by 24.49 ± 0.57 points.
* **Cross-axis effects.** Joint scaling was 4.11 points below the sum of the separate gains vertically and 4.11 points above it horizontally. The two axes interact.
* **Head dependence.** On the same images, joint scaling cost the 448-trained head 65.11 vertical and 57.63 horizontal points. Mean absolute displacement errors also went in opposite directions. For the 224 head they decreased by 50.53 and 22.68 points. For the 448 head they increased by 61.65 and 57.54 points.

The intervention changes which frozen readout can recover the magnitude of the move. Native 448 features already support good tracking with the 448-trained head. This is evidence that RoPE scale affects readout transfer in this model. It does not establish a general improvement in localization, a unique mechanism for the horizontal shortfall, or a classification benefit.

## Recovery from block 6

With rotations off in blocks 0–5, the 224 head on 448 inputs went from **34.75 to 80.47** vertically and **7.59 to 17.49** horizontally under joint scaling. The gains were 45.72 [43.91, 47.49] and 9.90 [8.40, 11.32] points. Horizontal tracking remained weak. Its native 224 reference was already only 9.52%, leaving a transfer gap of 1.92 points. Nineteen bootstrap draws had a nonpositive denominator. The horizontal percentage in the machine-readable file is unstable, so use the absolute gain here.

For the 448-trained head in this recovery condition, vertical tracking fell from 62.03 to 43.61 and horizontal tracking fell from 40.76 to 19.37. The recovery comparison uses the intact-trained frozen heads throughout.

## Evidence

Brackets are paired 95% bootstrap intervals across images. The ± values are paired standard errors. Native pooled and CLS tracking agreed with [PR 14](https://github.com/mahmoud-mannes/vit-sae-analysis/pull/14) within 0.006 points for both input sizes and schedules. Native feature checks passed bit for bit after removing the edits.

[Method and reproduction](METHOD.md) · [Scores](scores.csv) · [Paired contrasts](contrasts.csv) · [Decisions](decision.json) · [Per-image predictions](predictions.npz) · [Manifest](manifest.json)
