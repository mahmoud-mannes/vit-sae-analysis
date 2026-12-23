# Can fixed row and column offsets recover classification in blocks 6–8?

The [448 px scaling experiment](../../../../../results/runs/oxford_pets/rope_scale/README.md) changes only the RoPE reference grid inside Naver ViT-B. It compares frozen 224 and 448 placement heads on the same features. See the [protocol](SCALE.md).

The [late CLS and native direction tests](../../../../../results/runs/imagenet1k_val/rope_interventions/p4_offsets/late/README.md) measure how much patch rescue survives edits confined to CLS reads and compare both axes on the shared placement task. See the [decision rules](NATIVE_CLS.md).

For the follow-up, see the [finite-grid probes](../../../../../results/runs/imagenet1k_val/rope_interventions/p4_offsets/border/middle/README.md), [translation replication and CLS swaps](../../../../../results/runs/imagenet1k_val/rope_interventions/p4_offsets/border/replication/README.md), [ImageNet slot test](../../../../../results/runs/imagenet1k_val/rope_interventions/p4_offsets/means/README.md) and [comparison with prior work](LITERATURE.md).

The [earlier fixed-bias test](../../../../../results/runs/imagenet1k_val/rope_interventions/routing_recovery/FRAME.md) used blocks 6–10 on 768 Pets images. The [18.01-point loss](../../../../../results/runs/imagenet1k_val/rope_interventions/routing_recovery/WINDOW.md) used 6–8 on 3,669. These controls compare loss and restoration under the same schedule. See the [decision rule and probe protocol](PAPER.md).

## Comparison at 224

Use the original W8 classifier on Naver B, S and reg1-gap. Each edit keeps the total weight a patch assigns the prefix token, what the prefix reads, and all value vectors unchanged **at the edit site**. Later layers receive the altered representations. The Naver prefix is CLS. Reg1-gap has one register, separate Q/V biases and average patch pooling.

| Key | What happens |
|---|---|
| `baseline` | Ordinary model with RoPE throughout |
| `floor` | All blocks run without RoPE |
| `window` | Ordinary recovery with RoPE off in 0–5 and on in 6–11 |
| `none` | During recovery, patches choose among patches using unrotated scores in 6–8 |
| `row` or `col` | Add a fixed score for the signed row or column offset to `none` |
| `both` | Add both fixed scores |
| `scrambled` | Permute the nonzero distance magnitudes with seed 41963, preserving signs and zero |
| `flipped` | Reverse both signed offset tables |
| `symmetric` | Average opposite offsets on each axis, preserving the preference for a distance along that axis |
| `late_none`, `late_both` | Repeat none and both in 6–11 so the classifier has no later unedited layers |
| `intact_both` | Apply both in 0–11 using new tables fitted on intact activations |

In each edited head, average the patch queries and keys separately over 512 Oxford Pets training images during ordinary recovery. Use the Phase 1 split and preprocessing. Calculate the rotated minus unrotated score at these means. Read off 27 entries per axis for query index minus key index from −13 to +13. Verify their sum against every entry of the full fixed bias. This uses each backbone's actual phase table at 224, including reg1-gap's scaling. The image-dependent unrotated content scores stay active.

## Selection and measurement

- Use the [W8 protocol](../rebuttal/Paper5_W8_Single_Head_Controls.ipynb). Top-1 uses 5,000 official ILSVRC validation images. The loader disables fallback. SSDC uses the separate 1,000-image repack stream, Manhattan distance and the attention input to block 11. Report per-image permutations as primary and per-batch permutations for RB-0. The CPU generator uses seed 20260908 and the replay loader's one initial draw.
- For the three baselines log bit mismatches, top-1 differences and batch SSDC differences. Stop if the absolute difference exceeds 0.1 top-1 points or 0.001 SSDC. The original H100 and this A100 can disagree on individual predictions. These checks concern outputs. The manifest records transformed input digests for subsequent runs.
- The RB-0 head ranking used those same validation images. Split the ordered indices into two halves with seed 20260908. For each held-out half rank only on the other half by single-head top-1 loss in the saved RB-0 results. Break ties by block then head. Evaluate the top third (12 B, 6 S, 12 reg1-gap) and eight random groups with the same counts per block. Random seeds are 77183 and 77184. The ranking intervention differs from the patch-choice edit being evaluated.
- Report the total recovery (`window − floor`), patch-choice loss (`window − none`), restoration (`both − none`), remaining gap and comparison with scrambled offsets. Report selected-group results with their own losses. The two descriptive ratios use positive denominators only. Ratios above one indicate overshoot. Paired 95% intervals resample images 4,000 times with fixed head groups and fitted tables. The eight random losses show group variation separately.
- No new segmentation head training or resolution sweep. For the shared evaluator, use its frozen head and the context manager below.

## Offline checks

From the repository root, use a CPU environment with PyTorch, timm 1.0.29, NumPy, SciPy, Pillow and pytest. The tests instantiate random models locally, with synthetic tensors and no pretrained weights.

```bash
PYTHONPATH="$PWD/project_code/src" python -m pytest -q tests/test_rope_offsets.py
```

## Reproduction

Use a full checkout including the RB-0 files. In a sparse checkout, include `results/runs/imagenet1k_val/rope_interventions/rb0`. The [cuDNN check](../rebuttal/Paper5_RB1b_cuDNN_Check_executed.ipynb) supplies the package versions. W8 used an H100. Different devices may produce different anchors even with these packages.

Use the existing team environment when available. Alternatively, `bash project_code/src/experiments/rope/p4_offsets/prepare_env.sh "$scratch"` creates a fresh Linux Python 3.11 environment in private scratch and checks the loaded CUDA libraries. The requirements pin the observed packages, with transitive dependencies resolved by pip. Use the printed interpreter for the following commands. GPU runs require authorized access to the official validation split.

```bash
set -euo pipefail
# Set scratch to an empty private directory and durable to a persistent output directory.
export PYTHONPATH="$PWD/project_code/src"
export HF_HOME="${scratch:?}/hf" TORCH_HOME="$scratch/torch"
export TMPDIR="$scratch/tmp" PYTHONDONTWRITEBYTECODE=1
mkdir -p "$TMPDIR" "$scratch/inputs" "$scratch/results"
rb0="$PWD/results/runs/imagenet1k_val/rope_interventions/rb0"
python -m experiments.rope.p4_offsets.environment
# Rebuild the verified Phase 1 input ZIP if it was not retained.
(cd "$scratch" && python "$PYTHONPATH/experiments/rope/routing_recovery/frame_data.py")
python -m experiments.rope.p4_offsets.run --model naver --rb0 "$rb0" \
  --frame "$scratch/inputs/frame.zip" --output "${durable:?}"
```

Select `small` or `reg1_gap` for the other backbones. Run one writer per model directory. Restart with the same command after interruption. Atomic NPZ files store each completed arm and selected group. The manifest prevents reuse after code, model, environment or data changes. The summary, selection and model-specific tables live under the model name. Keep that directory on persistent storage. Dataset and model caches stay in scratch.

For the independent spatial measurements, use the public inputs below in the same environment. These steps need no official classification images. They do not produce a classifier decision. The normal-model fit uses a separate table file. Table construction subtracts the nearly equal dot products in float64 to avoid cancellation around zero. The model and saved tables stay in float32.

```bash
rr="$PYTHONPATH/experiments/rope/routing_recovery"
(cd "$scratch" && python "$rr/fetch.py" && python "$rr/onset_data.py")
curl -fL --retry 3 -o "$scratch/inputs/reg1_gap.safetensors" \
  https://huggingface.co/timm/vit_base_patch16_rope_reg1_gap_256.sbb_in1k/resolve/03acabbbf97c287ba7b0b3f29a04755f652eb5f0/model.safetensors
for m in naver small reg1_gap; do
  python -m experiments.rope.p4_offsets.spatial --model "$m" \
    --inputs "$scratch/inputs" --rb0 "$rb0" --output "$durable/spatial"
done
python -m experiments.rope.p4_offsets.controls.frozen --work "$scratch" \
  --spatial "$durable/spatial" --output "$durable/petcheck"
```

The two small NPZ files in `controls` are the original frozen linear head weights from `routing_recovery/window_run.py`, trained once on intact Pets features. The last command reuses them on the original 3,669 Pet test images. Reg1-gap has no existing Pet head. Use separate folders for classification, spatial results and this auxiliary check.

See the [224 px measurements](../../../../../results/runs/imagenet1k_val/rope_interventions/p4_offsets/README.md) for the auxiliary results and instructions to reproduce the tables on CPU. The position probes, SSDC and Pets head read the normalized input to block 11. Those measurements see edits through block 10, even when the classifier sees an edit in block 11.

Once all three official classification runs are complete, recheck the anchors and apply the joint decision rule with the following command.

```bash
python -m experiments.rope.p4_offsets.controls.verdict "$durable" "$rb0"
```

## Pinned offline classification

The A100 run staged the first 5,000 examples of the official validation split from two SHA-256 verified Parquet shards. The dataset revision and file hashes are pinned in [stage.py](controls/stage.py). For local staging, sign in to Hugging Face with an account authorized for ImageNet. Use the same file and row order as the streaming loader. Keep the images in private scratch storage. The classifier, intervention, bootstrap, ranking and anchor checks are shared with the streaming runner.

Prepare the weights and the public spatial data as above. When using a temporary cache, make the existing Hugging Face login available to the staging command through the account's usual local configuration. The GPU evaluation can then run offline. The A100 transfer used temporary file links and ran the same `stage.combine` function directly on the two verified source shards.

```bash
python -m experiments.rope.p4_offsets.controls.stage "$scratch/inputs"
for m in naver small reg1_gap; do
  HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
    python -m experiments.rope.p4_offsets.controls.staged --model "$m" \
      --inputs "$scratch/inputs" --rb0 "$rb0" --output "$durable/paper"
done
python -m experiments.rope.p4_offsets.controls.classification "$durable/classification" \
  --raw "$durable/paper" --rb0 "$rb0"
```

To replay the committed paired classification results on CPU, use NumPy and the following commands from the repository root. The replay verifies every paired contrast against the GPU summary, including the image bootstrap for the held-out head groups.

```bash
export PYTHONPATH="$PWD/project_code/src"
python -m experiments.rope.p4_offsets.controls.classification \
  results/runs/imagenet1k_val/rope_interventions/p4_offsets/classification
```

## Shared frozen evaluator

Use the same model and saved tables as the corresponding classification run. Keep the image order, normalization, readout and threshold fixed. Disable cross-arm feature caching.

```python
import numpy as np
import torch
from experiments.rope.p4_offsets.attention import BLOCKS, intervention

with np.load(model_directory / "tables.npz", allow_pickle=False) as saved:
    tables = {i: torch.from_numpy(saved[str(i)]) for i in BLOCKS}
with torch.no_grad(), intervention(backbone.eval(), "naver", "both", tables):
    score = evaluate(backbone, frozen_head, loader)
```
