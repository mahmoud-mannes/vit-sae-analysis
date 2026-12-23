# Late CLS projection controls

[Protocol fixed before scoring](../../../../../../project_code/src/experiments/rope/p4_offsets/SEEDS.md) · [Original study](../late/README.md) · [Scoring code](../../../../../../project_code/src/experiments/rope/p4_offsets/seed_run.py) · [NumPy analysis](../../../../../../project_code/src/experiments/rope/p4_offsets/seed_report.py)

## Comparison

Naver ViT-B at 224 px, original classifier, 5,000 ImageNet validation images in RB-0 order. Each source image is scored under every condition. We reuse the calibration protocol on the next 1,024 validation images. The first 768 supply the shuffled fit. A second shuffle supplies probe training features on these same 768 images and evaluation features on the remaining 256. The probes read normalized patch inputs before the key and value projections, upstream of any rotation. They do not access CLS.

The main comparison uses **restored patches**. We start with impaired CLS after block 8 and replace the patches with ordinary recovery patches. We also score the impaired state, ordinary recovery with its own CLS and the intact model. For each source trajectory, we record what the patches would supply at blocks 9–11. We then recompute only the CLS path with those patches fixed. In the primary comparison CLS reads unrotated patch keys. Its self-attention still uses its own evolving key and value. We repeat with native patch-key phases as a secondary check.

## What the control holds fixed

At each read, estimate the mean normalized patch input at each slot on the fitting set. Center these means across slots and take the leading singular directions covering 99% of squared singular values. The targeted and within-slot conditions remove exactly the same component of each patch's deviation from its fitted slot mean. The targeted condition then centers all slots on the global mean. The within-slot condition puts back each slot's own mean. This is the within-slot operation in [Jiwon's P2 pilot](https://github.com/mahmoud-mannes/vit-sae-analysis/blob/314f1064783b87b297ecda9d10d129d6c1ad480c/project_code/src/experiments/rope/p2_erasure/p2_pilot.py), applied just to the late inputs read by CLS.

The matched random controls use Gaussian matrices orthonormalized by QR on CPU in double precision and then cast to the model dtype. Each draw uses its listed seed in block 9, that seed plus one in block 10 and plus two in block 11. We use the same basis for both choices of mean and both phase settings within a site. The rank matches the original fit for that source and layer, including 162, 169 and 174 of 768 dimensions for restored patches.

## Reading the files

* [summary.csv](summary.csv) contains the four source trajectories plus `rescue`, the difference between restored and impaired top-1 under the same edit. Phase `off` removes patch-key rotations only in the late CLS read. `on` keeps those rotations. `fixed` denotes a deterministic contrast, `all6` includes the original draw and `new5` excludes it.
* `original` is the no-projection reference within each phase condition. For phase off this is the original study's `no_phase` arm. `means_only` subtracts the slot pattern without projecting. `target` subtracts it and projects. `within` keeps it and projects. Each cost is relative to `original` unless named `projection_after_means`, which is relative to `means_only`.
* `excess` is random minus targeted top-1 when the slot means are removed. `within_excess` makes the same comparison with means kept. `restore_means` is within-slot minus targeted top-1. `adjusted_restore_means` subtracts the corresponding change in the same-rank random arms.
* [seeds.csv](seeds.csv) separates each random draw. [probes.csv](probes.csv) gives held-out exact, row and column readout accuracy at each site. [manifest.json](manifest.json) records hashes and the runtime.
* All accuracy contrasts are in percentage points. The paired SE and percentile 95% intervals use the 5,000 images as units. Draws are averaged within each image before bootstrapping. The SD and range across bases are separate descriptions of random-control sensitivity. A small average effect need not imply that every image has the same prediction.

Within-slot variation can carry visual, spatial and mixed information. These controls test whether a cost persists when the slot means are kept. They do not make the removed directions exclusively visual or exclusively positional.

**Why the within-slot probe can be perfect.** For an orthonormal basis U, the within-slot output satisfies (x − (x − m) U Uᵀ) U = m U. Each slot therefore has a fixed signature in the selected directions even on new images. With the slot means removed, the same calculation gives g U at every slot. This is a property of the intervention. It gives no estimate of how well the unedited model represented coordinates.

## Replay

From the repository root with NumPy, run

```bash
p4=project_code/src/experiments/rope/p4_offsets
r=results/runs/imagenet1k_val/rope_interventions/p4_offsets
scratch=$(mktemp -d)
python "$p4/seed_report.py" "$r/seeds" "$r/late" "$scratch/replay"
# Optional figure with Matplotlib
python "$p4/seed_plot.py" "$scratch/replay"
```

[Paired correctness bits](paired.npz) and [held-out probe scores](probes.npz) suffice. The replay checks 32 earlier correctness vectors and the targeted probe arrays before writing the three tables.

For a full GPU run, follow the [pinned ImageNet setup](../means/README.md#reproduce-on-a-gpu), keeping both authorized shards and the original base weights. Use the verified interpreter and run

```bash
export PYTHONPATH="$PWD/project_code/src"
python -m experiments.rope.p4_offsets.seed_run "$inputs" "$r/late" "$scratch/run"
python "$p4/seed_report.py" "$scratch/run" "$r/late" "$scratch/replay"
```

Using the same run directory resumes complete batches if the manifest matches. A reference mismatch stops the run.
