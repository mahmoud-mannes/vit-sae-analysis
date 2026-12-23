# Keeping the slot means leaves the late CLS projection cost intact

The 4.48-point gap in [PR 13](../late/README.md) was stable across five additional random projections. **Keeping the slot means changed top-1 by 0.00 points** (95% paired interval −0.14 to +0.14). The excess cost over a random projection therefore gives little evidence on its own that late CLS reads need those means.

![Restored-patch top-1 is 63.40% with or without the means after targeting the same directions. Random projections cluster around 68%.](projection.png)

## What changed

We used the same 5,000 ImageNet images and the same Naver ViT-B patch trajectories. Both runs start with impaired CLS and restored patches after block 8. We changed only what CLS reads from patches in blocks 9–11. The main comparison removes the rotation from the patch keys supplied to CLS. The two rows below remove the same within-slot variation when projecting. They differ only in whether each slot gets its own fitted mean back or the shared global mean.

| Slot means | No projection | Random, six-draw average | Targeted | Random minus targeted |
|---|---:|---:|---:|---:|
| Removed | 69.80% | 67.99% | 63.40% | 4.59 points |
| Kept | 69.86% | 67.94% | 63.40% | 4.54 points |

* **Seed sensitivity.** The original and five new gaps were 4.48, 4.74, 5.08, 4.48, 4.64 and 4.12 points. The new draws averaged 4.61. Across all six the sample SD was 0.32 points. The image-paired 95% interval for the six-draw average was [3.80, 5.42].
* **Within-slot control.** Keeping the means while projecting cost 6.46 points against the corresponding 69.86% reference. Both targeted conditions got 3,170 images right. Keeping the means fixed seven errors and introduced seven others. The random-adjusted gain from keeping means was +0.05 points [−0.11, 0.22].
* **Patch rescue.** On impaired patches, keeping versus removing means gave 30.04% versus 30.18%. The advantage of restored over impaired patches was therefore 33.36 versus 33.22 points. The difference was +0.14 [−0.08, 0.36].
* **Native patch-key rotations.** With the rotations present in late CLS reads, the corresponding restored-patch scores were 63.70% with means and 63.84% without. The difference was −0.14 points [−0.30, 0.02].

## Interpretation

The classifier is sensitive to the directions we removed, even when slot means are preserved. Within-slot variation in those directions could carry contextualized visual features, spatial information, or both. The data do not identify that variation as pure content. The conclusion is specific to these direct late reads and to the effect of adding slot means back **after projection**.

The within-slot edit made exact slot decoding perfect at all three sites. It forces every input at a given slot to have the same coordinates along the selected directions. This mechanically reveals slot identity. In the targeted arm without slot means, exact decoding peaked at 0.75% on restored patches. These probe scores describe the edited inputs. See [the identity and its implications](METHOD.md#reading-the-files).

## Verification and replay

All 32 reference correctness arrays matched PR 13 on every image. All 36 regenerated calibration arrays (means, targeted directions and original random directions) matched the archived fit exactly. No new classifier training was involved.

[Protocol](../../../../../../project_code/src/experiments/rope/p4_offsets/SEEDS.md) · [Method and replay commands](METHOD.md) · [Paired estimates](summary.csv) · [Individual draws](seeds.csv) · [Probe diagnostics](probes.csv)
