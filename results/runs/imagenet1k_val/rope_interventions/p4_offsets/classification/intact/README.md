# How much of the intact model's accuracy do the tables recover?

On 5,000 ImageNet validation images at 224 px, removing patch offsets in every block cost **45.18 to 59.06 top-1 points**. Adding fixed row and column tables to the same content scores restored **93.36% to 95.66%** of that loss.

| Model | Native top-1 | No patch offsets | Signed tables | Gain (points) | Loss restored (95% CI) |
|---|---:|---:|---:|---:|---:|
| Naver ViT-B | 84.64% | 39.46% | 82.06% | 42.60 | 94.29% [92.83, 95.72] |
| Naver ViT-S | 81.36% | 22.30% | 77.44% | 55.14 | 93.36% [92.03, 94.68] |
| reg1-gap | 83.88% | 30.94% | 81.58% | 50.64 | 95.66% [94.45, 96.84] |

For ViT-B, the tables recover 42.60 of the 45.18 points lost. Each row uses its own denominator, `(signed - no offsets) / (native - no offsets)`. We resampled images jointly across conditions 4,000 times with seed 4132, recomputed the ratio in each draw and took the 2.5th and 97.5th percentiles. The intervals hold the models and fitted tables fixed.

## What changed in all 12 blocks?

In every head, a patch chose among patches, including itself, using unrotated query-key scores. The signed condition added a fixed score for each signed row and column offset. We reused the [intact tables](../../../../../../../project_code/src/experiments/rope/p4_offsets/border/references) fit on 512 Pets training images. The no-offset condition supplied all-zero tables to that same `intact_both` code path.

Both conditions kept the usual RoPE calculation for how much attention a patch gave CLS or the register, and for what that prefix token read. Each block recomputed these quantities from its own incoming activations. Changing the patch mixture earlier could therefore change later prefix reads.

Turning RoPE off everywhere also changes those prefix interactions. It gave 38.84%, 24.06% and 29.50% in the same model order. The [earlier recovery experiment](../README.md) disabled RoPE in blocks 0-5 and primarily edited blocks 6-8. Its 86.7%, 86.0% and 92.7% measure a different loss. The present result concerns classification with fixed offsets. It leaves open how the model reconstructs absolute coordinates.

## Checks and reproduction

- [Correctness vectors](top1.npz) contain five rows of 5,000 bits per model in the order stored in `arms`. [Paired estimates](results.csv) include percentage-point differences, paired standard errors and intervals. [Run metadata](manifest.json) records input, checkpoint, table and output hashes.
- All 60,000 correctness bits across the four repeated conditions per model matched [PR #10](https://github.com/mahmoud-mannes/vit-sae-analysis/pull/10). The three RB-0 baselines per model matched independently. On the first eight images per model, zero tables and omitting the bias addition gave identical logits.
- The [replay](../../../../../../../project_code/src/experiments/rope/p4_offsets/controls/intact.py) checks the reference vectors and recomputes every numeric CSV field. From the repository root with Python 3.11 and NumPy, run

```bash
export PYTHONPATH="$PWD/project_code/src"
python -m experiments.rope.p4_offsets.controls.intact
```

For an optional GPU comparison, use the [pinned environment and staging instructions](../../../../../../../project_code/src/experiments/rope/p4_offsets/README.md). Put the three checkpoints (`base.safetensors`, `small.safetensors`, `reg1_gap.safetensors`) and the authorized staged `official.parquet` and `official.json` in the same input directory. The recorded run used PyArrow 27.0.0 to assemble the Parquet file. Set `inputs` to that directory and run

```bash
python -m experiments.rope.p4_offsets.controls.intact --inputs "$inputs"
```

This compares all 15 forwards over the full split with the saved correctness vectors. It requires exact agreement, which can be sensitive to hardware. The original run used an A100 and a 0.1-point stopping tolerance for reference accuracy. All four comparisons per model matched exactly.
