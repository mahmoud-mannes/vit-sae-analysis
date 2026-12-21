# Can fixed row and column offsets recover classification in blocks 6–8?

**Proposed experiment for team review.** The [earlier fixed-bias test](../../../../../results/runs/imagenet1k_val/rope_interventions/routing_recovery/FRAME.md) used blocks 6–10 on 768 Pets images. The [18.01-point loss](../../../../../results/runs/imagenet1k_val/rope_interventions/routing_recovery/WINDOW.md) used 6–8 on 3,669. This implementation puts the loss and the restoration on the same inputs and schedule. It contains no new pretrained results.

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

In each edited head, average the patch queries and keys separately over 512 Oxford Pets training images during ordinary recovery. Use the Phase 1 split and preprocessing. Calculate the rotated minus unrotated score at these means. Read off 27 entries per axis for query index minus key index from −13 to +13. Verify their sum against every entry of the full fixed bias. This uses each backbone's actual phase table at 224, including reg1-gap's scaling. The image-dependent unrotated content scores stay active.

## Selection and measurement

- Use the [W8 protocol](../rebuttal/Paper5_W8_Single_Head_Controls.ipynb). Top-1 uses 5,000 official ILSVRC validation images. The loader disables fallback. SSDC uses the separate 1,000-image repack stream, Manhattan distance and the attention input to block 11. Report per-image permutations as primary and per-batch permutations for RB-0. The CPU generator uses seed 20260908 and the replay loader's one initial draw.
- Before fitting tables, require exact agreement on all 5,000 correctness indicators for each of the three baselines, plus per-batch SSDC agreement within 0.000002. This checks outputs, not image identity. The manifest records the actual transformed input digests for subsequent runs.
- The RB-0 head ranking used those same validation images. Split the ordered indices into two halves with seed 20260908. For each held-out half rank only on the other half by single-head top-1 loss in the saved RB-0 results. Break ties by block then head. Evaluate the top third (12 B, 6 S, 12 reg1-gap) and eight random groups with the same counts per block. Random seeds are 77183 and 77184. The ranking intervention differs from the patch-choice edit being evaluated.
- Report the total recovery (`window − floor`), patch-choice loss (`window − none`), restoration (`both − none`), remaining gap and comparison with scrambled offsets. Report selected-group results with their own losses. The two descriptive ratios use positive denominators only. Ratios above one indicate overshoot. Paired 95% intervals resample images 4,000 times with fixed head groups and fitted tables. The eight random losses show group variation separately.
- No new segmentation head training or resolution sweep. For the shared evaluator, use its frozen head and the context manager below.

## Offline checks

From the repository root, use a CPU environment with PyTorch, timm 1.0.29, NumPy, SciPy, Pillow and pytest. The tests instantiate random models locally, with synthetic tensors and no pretrained weights.

```bash
PYTHONPATH="$PWD/project_code/src" python -m pytest -q tests/test_rope_offsets.py
```

## Reproduction after design review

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
