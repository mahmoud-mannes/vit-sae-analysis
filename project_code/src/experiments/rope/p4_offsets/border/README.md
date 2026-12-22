# Can the model use the outer rows to track movement?

**Start with the [revised test](REVISION.md).** Use the same environment, weights and data preparation below. Replace the loop over `probe placement split` with `for method in refit middle; do`, and choose a separate empty durable directory. `refit` trains only coordinate probes. `middle` keeps the functional heads frozen and reruns the matched comparison with blank side patches. The original frozen and adjacent-row pilot remains reproducible below. The two tests share images.

In the combined archive, run these commands for the revised results. The original pilot lives in the separate `pilot/out` directory. Use that path instead of `out` for the original `report.py` command below.

```bash
b=project_code/src/experiments/rope/p4_offsets/border
python "$b/revised_report.py" out revised
python "$b/revised_figure.py" revised
```

The new `effects.csv` labels the control as middle. The raw NPZ names retain the runner's original key `inner`. See each model's `sites.json` for the exact zero-based indices. Frozen counts and per-condition counts are paired on the same images. Raw per-condition NPZ files also include validation results, selected epochs, standardization and learned linear weights.

## Original pilot

The primary test uses intact ViT-B with fixed signed relative offsets for conditional patch choice. See [the protocol](PROTOCOL.md), [the decisions fixed before scoring](READING.md) and [the later exploratory decomposition](DIAGNOSTIC.md). We ran the preplanned secondary comparisons after the primary test failed. The exploratory analysis cannot override it.

## Replay the paired statistics

From the archive root run the following with Python and NumPy. Only the figure requires Matplotlib. The archive includes per-image counts and predictions in `out/`. They are separate from the Git summary.

```bash
b=project_code/src/experiments/rope/p4_offsets/border
sha256sum -c --quiet gpu.sha256
python "$b/report.py" out replay
python "$b/figure.py" replay
```

Each row of `effects.csv` gives a condition or paired contrast, with a sample SE and percentile interval from 4,000 resamples of whole images. The boolean flags a positive mean over three SE, including for diagnostic arms. Use `decision.json` for the planned conjunction. The blockwise head, projection and residual RMS changes and mean attention total variation appear in `perturbations.csv`. The raw NPZ files retain per-example values and donor sizes.

- `probe` compares 1,000 independently shuffled images from the fixed spatial split. The classifier reads the normalized input to block 11. This readout sees edits through block 10. No top-1 accuracy is computed on these images.
- `floor`, `tables` and `native` compare two placements per source using frozen intact-trained heads. For each of 768 sources, the primary movement is 700 times the difference in normalized predicted y. A score of 100 tracks the full two-patch translation. Zero predicts no displacement and negative scores track backwards. The center-only readout omits the two edited bands. Horizontal controls use the corresponding x coordinate.
- `split` is the exploratory factorial analysis. Off here keeps fixed tables in place. The letters c, z and r denote the rotated patch-to-prefix logit, the rotated patch competition in the gate, and the reverse prefix read. The prefix is CLS on Naver and a register on reg1-gap. All arms retain the same rule for conditional patch choice.

## Rerun on a GPU

Start at the repository root with a fresh private scratch directory and durable output folder. Use a Linux A100-PCIE-40GB matching the original manifest, Python 3.11 and the parent environment pins. The runner explicitly checks the device, loaded versions, source hashes on resume, input hashes and prior anchor counts. Use LF line endings. The downloads are the pinned model weights, the existing spatial repack and Oxford Pets. The separate official 5k validation split is unnecessary here.

```bash
set -euo pipefail
umask 077
scratch=$(mktemp -d)
durable="$PWD/border-run"
mkdir -p "$scratch/inputs" "$scratch/results" "$durable"
p4=project_code/src/experiments/rope/p4_offsets
bash "$p4/prepare_env.sh" "$scratch"
py=$(echo "$scratch"/p4-env.*/venv/bin/python)
export PYTHONPATH="$PWD/project_code/src" PYTHONDONTWRITEBYTECODE=1
rr="$PYTHONPATH/experiments/rope/routing_recovery"
(
  cd "$scratch"
  "$py" "$rr/fetch.py"
  "$py" "$rr/frame_data.py"
  curl -fsSL --retry 3 -o inputs/reg1_gap.safetensors \
    https://huggingface.co/timm/vit_base_patch16_rope_reg1_gap_256.sbb_in1k/resolve/03acabbbf97c287ba7b0b3f29a04755f652eb5f0/model.safetensors
)
mkdir -p "$durable/out"
cp "$scratch/results/frame_data.json" "$durable/out/"
export HF_HUB_OFFLINE=1
for method in probe placement split; do
  for m in naver small reg1_gap; do
    "$py" -m "experiments.rope.p4_offsets.border.$method" "$m" \
      --work "$scratch" --output "$durable/out"
  done
done
"$py" "$p4/border/report.py" "$durable/out" "$durable/replay"
```

Repeat the loops to resume completed arms with unchanged manifests. Preserve the output directory off the GPU host. The `references` directory contains the previous per-image probe counts, intact-trained probe weights, fixed intact-fit tables and Naver placement heads. Reg1-gap fits its placement readout once on intact features and reuses it. No head is refit on an edit. The shared dense evaluator is separate from this paired translation test.
