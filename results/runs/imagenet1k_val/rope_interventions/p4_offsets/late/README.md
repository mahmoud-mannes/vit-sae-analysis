# Does CLS need position when it reads the recovered patches?

**[Follow-up with six random draws and the within-slot control](../seeds/README.md).** The targeted projection scored 63.40% with the slot means kept and 63.40% with them removed. The excess cost over random projections persists with those means intact.

**On Naver ViT-B, most of the classification gain survived changes to how CLS reads patches in blocks 9–11.** Dropping the patch-key rotations for CLS and subtracting slot means retained 34.52 of 35.00 points. A stronger projection reduced exact-slot decoding below the chosen cutoff and retained 33.22 points. That projection also hurt accuracy more than a random projection. These results concern the *late reads* and leave room for spatial information in the residual stream.

[Decision rules](../../../../../../project_code/src/experiments/rope/p4_offsets/NATIVE_CLS.md) · [All scores](scores.csv) · [Probe results](probes.csv) · [Placement results](placement.csv) · [Reproduction](#reproduction)

## ImageNet classification

The test uses the original 5,000 validation images at 224 px and the model's own classifier. Blocks are zero-indexed. We constructed two inputs to block 9 from the [earlier patch swap](../means/README.md).

* **Impaired (B)**. RoPE is off in blocks 0–5. In 6–8, patches choose among patch keys with unrotated scores. The total attention weight given to CLS and the reverse direction remain native.
* **Restored (P)**. Start with the exact same CLS as B and replace all patches after block 8 with patches from ordinary recovery (RoPE on from block 6). Before the late edits, P scores 70.10% and B scores 35.10%. This gives a **35.00-point** patch rescue. Ordinary recovery including its own CLS scores 70.52%.

We saved the normalized patch inputs to attention in blocks 9, 10 and 11 separately for each trajectory. We then replayed CLS against those fixed inputs. The CLS state evolves through its own attention, residuals and MLP. Its changes cannot feed back into the saved patch trajectory. This preserves the contextualization computed by the source run. It tests the direct read by CLS, excluding indirect effects through later patch updates.

Each row edits **both** P and B. Retained rescue is 100 × (edited P − edited B) / 35.00. The intact column repeats the late edit in a normally operating model with no early impairment.

| What CLS reads | Intact top-1 | B top-1 | P top-1 | P − B | Retained % [95% CI] |
|---|---:|---:|---:|---:|---:|
| Original | 84.64 | 35.10 | 70.10 | 35.00 | 100 |
| Permuted patch phases | 84.70 | 35.02 | 69.98 | 34.96 | 99.89 [98.75, 101.02] |
| No patch-key rotation | 84.54 | 35.14 | 69.86 | 34.72 | 99.20 [97.61, 100.75] |
| Slot means removed from K and V inputs | 84.62 | 35.24 | 70.10 | 34.86 | 99.60 [98.98, 100.18] |
| Both edits above | 84.54 | 35.28 | 69.80 | 34.52 | **98.63 [97.05, 100.23]** |
| Both plus targeted projection | 81.22 | 30.18 | 63.40 | 33.22 | **94.91 [91.42, 98.50]** |
| Both plus same-rank random projection | 83.90 | 32.66 | 67.88 | 35.22 | 100.63 [98.06, 103.17] |

The joint edit cleared the prespecified majority rule. **The probe check failed for mean subtraction alone.** It passed for the stronger projection. With phase removed, the targeted projection cost P **4.48 ± 0.46** more points than the random projection and cost B **2.48 ± 0.45** more. The difference in rescue was **2.00 ± 0.61** points (paired SE). Thus a substantial absolute cost coexists with a large retained advantage. Each trajectory uses its own estimated subspace and rank. This test cannot attribute the excess cost uniquely to coordinates. A subspace associated with position can also contain useful image features.

### What the edits remove

The phase edit uses the unrotated keys of patches for the CLS query. Values, CLS self key and CLS self value use the original calculation on the incoming states. The permutation control assigns each patch another slot's rotation, leaving each key paired with its own value. Permuting already rotated keys **together** with values preserves attention up to rounding. The original, identity replay and joint permutation predictions all agreed for all four trajectories on all 5,000 images. Maximum absolute logit discrepancy was 0.000013. All four original correctness arrays matched prior results exactly.

At each layer, estimate the average normalized patch input at each slot using independently shuffled patch content on 768 separate images. Subtract each slot's deviation from the global mean on the copy supplied to the key and value projections. The stronger edit also projects away directions spanning 99% of the centered slot means' squared singular values, around the global mean. The random control removes an orthonormal subspace of the same rank after the same subtraction. For P the [ranks](ranks.json) are 162, 169 and 174 out of 768. The random baseline uses one seeded draw per layer.

We fit linear ridge probes separately for each transformed input, before key rotation. We used a second shuffle of the 768 calibration images for probe fitting so the fitted slot means do not algebraically zero the target covariance. We held out the next 256 images for evaluation. The ridge penalty is 0.001 times the average diagonal of the centered Gram matrix. These are diagnostics for this experiment, separate from P2.

| P inputs across blocks 9–11 | Max exact % | Max row % | Max column % |
|---|---:|---:|---:|
| Original | 2.29 | 22.08 | 12.98 |
| Mean subtraction | 3.60 | 10.20 | 10.17 |
| Mean subtraction and projection | 0.75 | 8.44 | 8.16 |

The cutoff is 2.04% exact. Uniform chance is 0.51% exact and 7.14% per axis. The fixed subtraction can itself introduce a slot pattern through estimation noise. The rise in exact decoding after subtraction warrants caution. Even after projection, the individual axes retain some decodability. The evidence supports a large contribution from already contextualized patches. It does not establish that these patches contain only content or that earlier CLS reads can dispense with position.

The [checks](checks.json) include all four probe maxima and paired projection contrasts. Intervals use 4,000 paired bootstrap resamples of test images, seed 4132, conditional on the calibration fit and projection draw.

## Native direction on the shared placement task

We used [PR 12's frozen heads](https://github.com/mahmoud-mannes/vit-sae-analysis/pull/12) on 1,000 Oxford Pets sources. Each pet moves four patches down or right. Tracking is the signed predicted displacement as a percentage of the actual move. We reflected row or column phases for **all patch queries and patch keys** in blocks 6–8, changing only the distribution among patches. Both prefix directions and the total attention mass given to the prefix retain their native computation. All intact, off, from-6 and no-edit reconstruction checks met the 0.1-point tolerance.

| Model | Pooled axis | Intact | Row flip | Column flip | Matching flip cost | Extra cost vs other flip ± SE |
|---|---|---:|---:|---:|---:|---:|
| ViT-B | Vertical | 87.57 | 36.41 | 86.18 | 51.17 | 49.77 ± 0.41 |
| ViT-S | Vertical | 93.87 | 54.65 | 91.18 | 39.22 | 36.54 ± 0.55 |
| reg1-gap | Vertical | 69.25 | 59.65 | 66.49 | 9.60 | 6.84 ± 0.26 |
| ViT-B | Horizontal | 74.54 | 70.29 | 69.95 | 4.59 | **0.34 ± 0.35** |
| ViT-S | Horizontal | 78.05 | 78.06 | 75.52 | 2.53 | 2.54 ± 0.35 |
| reg1-gap | Horizontal | 72.22 | 65.10 | 59.41 | 12.81 | 5.69 ± 0.25 |

All three passed the vertical comparison. ViT-S and reg1-gap passed both axes. The ViT-B column flip hurt horizontal tracking, but the row flip hurt almost as much. No native pooled score reversed sign. The separate fixed-table experiment reproduced the **pooled vertical reversal on ViT-B only** (37.70% to −29.94%, column control 37.75%). The secondary CLS readout also reversed on S. The [CSV](placement.csv) includes both readouts and the intact usability gates. This changes the protocol and reuses some previous images. It is not a new independent sample.

## Reproduction

### NumPy replay from the repo root

```bash
p4=project_code/src/experiments/rope/p4_offsets
r=results/runs/imagenet1k_val/rope_interventions/p4_offsets
scratch=$(mktemp -d)
python "$p4/late_report.py" "$r/late" "$r" "$scratch/replay"
python "$p4/native_report.py" "$r/late/positions.npz" "$scratch/replay/placement.csv"
```

[Paired correctness and replay errors](paired.npz), [held-out probe scores](probes.npz) and [placement predictions](positions.npz) contain no images. The [ImageNet manifest](manifest.json) and [placement manifests](placement.json) record the environment, weights and source hashes.

### Full GPU runs

Use Linux Python 3.11 and the interpreter printed by `bash "$p4/prepare_env.sh" "$scratch"`. Use a private scratch directory with space for the environment, model files and datasets. Set `inputs="$scratch/inputs"`. Follow the [ImageNet setup](../means/README.md#reproduce-on-a-gpu) through staging the two pinned shards and the base checkpoint. For placement also provide the timm model.safetensors for `vit_small_patch16_rope_224.naver_in1k` and `vit_base_patch16_rope_reg1_gap_256.sbb_in1k` as small.safetensors and reg1_gap.safetensors in that input directory. All three digests are checked.

Placement needs the PR 12 source and frozen heads at 00b7219fae1444f52d6622f4bfaf3214dbabd8b0. Extract just the suite and its heads into scratch so the P4 modules still come from this branch. The commands assume the upstream repository is named upstream.

```bash
git fetch upstream refs/pull/12/head
mkdir -p "$scratch/suite"
git archive 00b7219fae1444f52d6622f4bfaf3214dbabd8b0 project_code/src/dense_prediction results/runs/oxford_pets/dense_prediction | tar -x -C "$scratch/suite"
export PYTHONPATH="$PWD/project_code/src"
python -m experiments.rope.p4_offsets.late_run "$inputs" "$r" "$scratch/cls"
python "$p4/late_report.py" "$scratch/cls" "$r" "$scratch/replay"
export DENSE_DATA="$scratch/pets"
PYTHONPATH="$scratch/suite/project_code/src:$PYTHONPATH" python -m experiments.rope.p4_offsets.native_axes "$inputs" "$scratch/axis"
python "$p4/native_report.py" "$scratch/axis" "$scratch/replay" --pack
```

Reusing each job's output path resumes completed batches or conditions. A changed manifest requires a fresh output path.
