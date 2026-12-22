# What reaches the ViT-B classifier after block 8?

**The image-specific remainder recovered 94.13% of the top-1 gap. The slot means recovered 11.07%. The joint rule failed.** The [rule fixed before scoring](../../../../../../project_code/src/experiments/rope/p4_offsets/SLOT_TEST.md) required at least two thirds from the remainder and strictly less than 10% from means. The means estimate exceeded the cutoff by 0.378 top-1 points (paired SE 0.317). Its interval spans the cutoff.

## What we replaced

For the same image we ran Naver ViT-B twice at 224 px. Both runs switch RoPE off in blocks 0–5. Ordinary recovery (A) turns it back on in block 6. In the impaired run (B), patches use unrotated scores to choose **among patches** in 6–8. The model still uses native attention in both CLS directions, including the native competition for attention to CLS.

Immediately after block 8 we replaced patch states or CLS, then ran ordinary blocks 9–11 and the original classifier. At each patch slot we estimated the mean difference d = mean(A) − mean(B) on 1,024 separate ImageNet validation images, rows [5000, 6024). No calibration labels were used. We checked for duplicate encoded images across all 6,024 rows. Both endpoints matched the [previous run](../classification/README.md) on every correctness bit.

| State supplied to block 9 | Top-1 (%) | Gain over B (points) | Fraction of 35.42-point gap (%) with 95% CI |
|---|---:|---:|---:|
| Impaired B | 35.10 | 0 | 0 |
| B patches + d | 39.02 | 3.92 | 11.07 [9.33, 12.89] |
| A patches − d | 68.44 | 33.34 | 94.13 [92.64, 95.62] |
| All A patches | 70.10 | 35.00 | 98.81 [97.96, 99.66] |
| A CLS only | 37.08 | 1.98 | 5.59 [4.47, 6.74] |
| Ordinary recovery A | 70.52 | 35.42 | 100 |

Unspecified states come from B. Fractions use the same 5,000 images. Intervals resample images jointly across all arms 4,000 times with seed 4132, conditional on the fitted means. Gains need not add. Combining both patch corrections gave 2.26 points less than the sum of their separate gains (paired SE 0.41).

## How much of the mean shift depends on the slot?

* Applying one vector averaged over the 196 slots gave **38.36%** top-1 (+3.26 points). Applying only the slot-varying component gave **36.00%** (+0.90). Permuting the full shifts across slots gave **38.54%**. These secondary controls suggest a sizable part of the means benefit survives without correct spatial assignment. They do not change the decision.
* Fitting each calibration half separately gave 10.67% and 11.12% gap recovery from means. The remainder recovered 94.35% and 94.13%. Replacing its patch states with those from a different image (cyclic shift within each batch) reduced top-1 to 0.06%.
* The remainder can carry image-dependent spatial structure. Slot means can capture typical visual content as well as position. This test establishes a large difference in classification rescue between the two interventions. It cannot identify a pure content code or exclude functional position.

## Replay without a GPU or ImageNet

From the repository root with NumPy installed, run

```bash
p4=project_code/src/experiments/rope/p4_offsets
results=results/runs/imagenet1k_val/rope_interventions/p4_offsets
python "$p4/slot_report.py" "$results/means/paired.npz" "$results/classification/top1.npz" /tmp/p4-slot-report
```

[Paired correctness](paired.npz) contains one 5,000-element binary vector per arm in original order. The script checks both endpoints before writing [scores](scores.csv) and [decision margins](decision.json). The [manifest](manifest.json) records the software, split, model and source digests.

## Reproduce on a GPU

Use the Python 3.11 environment printed by `bash "$p4/prepare_env.sh" "$scratch"` with an existing private scratch directory. Activate that environment. With authorized Hugging Face access to ILSVRC/imagenet-1k, stage both complete pinned validation shards. Keep them for calibration. Supply the original timm `vit_base_patch16_rope_224.naver_in1k` model.safetensors as `$inputs/base.safetensors` (SHA-256 checked in [spatial.py](../../../../../../project_code/src/experiments/rope/p4_offsets/spatial.py)).

```bash
export PYTHONPATH="$PWD/project_code/src"
inputs="$scratch/inputs"
python -m experiments.rope.p4_offsets.controls.stage "$inputs"
python -m experiments.rope.p4_offsets.slot_swap "$inputs" "$results/classification/top1.npz" "$scratch/slots"
python "$p4/slot_report.py" "$scratch/slots/paired.npz" "$results/classification/top1.npz" "$scratch/replay"
```

Use the same input and output paths to resume completed batches. The runner checks model and transformed image digests, reconstructs the clean patches from the two corrections, checks suffix predictions against full forward passes and verifies both endpoint arrays batch by batch.
