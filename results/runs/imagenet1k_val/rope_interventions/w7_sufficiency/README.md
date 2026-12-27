# W7 positional feature transfer on ImageNet-1K

With both axes selected, restoring positional features to their original patch locations beat matched random features and shuffled locations for top-1 accuracy in all 16 model and SAE combinations. Each difference exceeded three paired standard errors. DINO has no native classification head. Its three summaries contain SSDC and position probes.

[Condition scores](tables/scores.csv) · [Paired differences](tables/contrasts.csv) · [Correctness arrays](outputs/) · [Intervention and Pets results](../../../oxford_pets/dense_prediction/w7_sufficiency/README.md)

## Can a small set of features restore classification?

The recipient starts without patch positional embeddings. At the input to block 2 we transfer selected SAE contributions from an intact pass on the same image. The matched control uses other features outside the row and column union. The shuffled control permutes the patch locations of the selected donor features.

Top-1 is measured on unshuffled validation images at 224 px. The last three columns average four SAEs (top-64 or top-96 with 5× or 8× expansion). Brackets give the range across configurations.

| Model | Images | Intact | No patch PE | Selected [range] | Matched | Shuffled |
|---|---:|---:|---:|---:|---:|---:|
| Supervised | 5,000 | 81.2 | 24.9 | 76.5 [75.6, 77.2] | 28.3 | 28.4 |
| DeiT-III | 5,000 | 84.6 | 23.5 | 82.9 [82.8, 83.2] | 26.5 | 23.5 |
| SAM | 1,000 | 81.0 | 40.0 | 80.0 [79.9, 80.2] | 44.5 | 33.5 |
| AugReg | 1,000 | 78.6 | 28.3 | 73.7 [73.5, 73.9] | 33.4 | 28.0 |

The CSVs give each configuration separately. Each difference is first minus second, in percentage points for accuracy. We calculated its SE using paired correctness on the same examples. These SEs condition on the matched draw. All configurations share the same validation stream.

## What can the probe read after shuffling?

For the supervised model, the block 11 exact-position probe achieved about 5.3% with either original or shuffled placement of the transferred features. Top-1 was 76.5% and 28.4% respectively. The donor-slot permutation is fixed across examples, so a probe trained on that condition can learn a consistent reassignment of positions.

The table gives exact patch-index accuracy (%) for the joint selection, averaged as above. Chance is 1/196, about 0.51%. Each link opens the corresponding full run with all 12 layers of SSDC, exact, row and column probes.

| Model | Intact | No patch PE | Selected | Matched | Shuffled | JSONs |
|---|---:|---:|---:|---:|---:|---|
| Supervised | 5.82 | 0.56 | 5.28 | 0.64 | 5.27 | [both](imagenet1k_supervised_224_both_full_ca1a78ea5f.json) · [row](imagenet1k_supervised_224_row_full_ca1a78ea5f.json) · [column](imagenet1k_supervised_224_column_full_ca1a78ea5f.json) |
| DeiT-III | 24.14 | 0.50 | 26.44 | 1.51 | 26.58 | [both](imagenet1k_deit3_224_both_full_ca1a78ea5f.json) · [row](imagenet1k_deit3_224_row_full_ca1a78ea5f.json) · [column](imagenet1k_deit3_224_column_full_ca1a78ea5f.json) |
| DINO | 74.50 | 0.58 | 48.84 | 0.95 | 41.93 | [both](imagenet1k_dino_224_both_full_08305ad02d.json) · [row](imagenet1k_dino_224_row_full_08305ad02d.json) · [column](imagenet1k_dino_224_column_full_08305ad02d.json) |
| SAM | 84.96 | 0.54 | 75.59 | 1.78 | 71.90 | [both](imagenet1k_sam_224_both_full_d9de4603bd.json) · [row](imagenet1k_sam_224_row_full_d9de4603bd.json) · [column](imagenet1k_sam_224_column_full_d9de4603bd.json) |
| AugReg | 25.32 | 0.46 | 21.10 | 0.68 | 20.56 | [both](imagenet1k_augreg_224_both_full_d9de4603bd.json) · [row](imagenet1k_augreg_224_row_full_d9de4603bd.json) · [column](imagenet1k_augreg_224_column_full_d9de4603bd.json) |

For SSDC and probes, W7 shuffles input patches with one permutation per batch and replays it for the paired donor and recipient. This is separate from shuffling the transferred features. The first 1,000 images give a 600/200/200 train, validation and test split by image. The probes report held-out accuracy at the best validation epoch out of 20. Restoration conditions reuse the pre-edit probe scores at blocks 0 and 1 from the no-patch-PE run. The CSVs report block 11 at the attention input. Probe values are fractions in JSON and percentages in CSV. SSDC remains a correlation.

## Inputs and verification

The run used the first two Parquet shards of [ILSVRC/imagenet-1k](https://huggingface.co/datasets/ILSVRC/imagenet-1k/tree/49e2ee26f3810fb5a7536bbf732a7b07389a47b5) in validation order. Matching used the first 200 examples. The [input preparation code](../../../../../project_code/src/experiments/rope/p4_offsets/controls/stage.py) records the shard hashes. Confirm that the W7 loader reads the official split and that the ordered label hashes match `sampled_labels`. The loader has a fallback dataset with a different order.

The 168 NPZs contain labels and correctness bits. There are no DINO classifier arrays. The published JSON paths are repository-relative. The CPU check verifies the [manifest](results.sha256), recomputes top-1 and paired errors, and checks stored probe and SSDC contrasts across layers. Recomputing activations requires the original models and data.

Against the [previous W7 parameter sweeps](../w7/), intact and no-patch-PE top-1 matched for supervised, SAM and AugReg. Both DeiT-III scores were 0.02 points lower, equivalent to one fewer correct prediction over 5,000 images.

[CPU replay and GPU reproduction for both suites](../../../oxford_pets/dense_prediction/w7_sufficiency/README.md#reproduction)
