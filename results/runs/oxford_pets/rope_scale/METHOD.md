# RoPE coordinate scaling at 448 px

[Protocol](../../../../project_code/src/experiments/rope/p4_offsets/SCALE.md) · [GPU runner](../../../../project_code/src/experiments/rope/p4_offsets/scale_run.py) · [NumPy analysis](../../../../project_code/src/experiments/rope/p4_offsets/scale_report.py) · [Pinned dense suite](https://github.com/mahmoud-mannes/vit-sae-analysis/tree/8b0173ac051c34f8ced2d2a8b86e37c172422a3b/project_code/src/dense_prediction)

## Holding the image and model fixed

One Naver ViT-B/16 checkpoint processes the same 1,000 valid Oxford Pets test sources in the suite's order. Each source appears in four placements, a pair for each direction. The 448 image uses a 28 × 28 patch grid. A 16 × 16 thumbnail moves eight patches horizontally or vertically. The 224 reference uses a 14 × 14 grid, an 8 × 8 thumbnail and a four-patch move. The target shift is 2/7 of the image in either case.

Every 448 condition uses the same pixels and token count. Changing timm's rotary reference grid is the only intervention within each schedule. The native model uses raw patch indices. We keep all frequency bands and the coordinate origin. The row-only condition maps row r to r/2, the column-only condition maps column c to c/2, and joint scaling does both. The coordinates then run from 0 through 13.5 along a scaled axis. No wrapping, image resizing between interventions, learned scale or retraining is involved.

Scaling affects every rotated patch query and key, including their interactions with CLS. In the intact schedule RoPE is active throughout. In the recovery schedule the first six blocks receive no phases. We read the normalized input to the last block's attention, so the readout reflects updates through block 10. Each forward pass supplies the same features to two frozen heads trained on native 224 and native 448 features. The heads never adapt to the scaled conditions. The shared suite provides both a mean-patch readout and a separate CLS readout.

## Metrics and controls

For each source, subtract the first predicted coordinate from the second along the movement axis. Divide by the known displacement and multiply by 100. Negative tracking indicates reversed movement, zero means none, 100 follows the entire move and scores above 100 overshoot. The reported displacement MAE is the average absolute difference from 100 over images. It measures movement error, not absolute location error. The secondary direction score uses the suite's 1% dead zone with half credit for no movement.

The transfer gap is native 224 tracking minus native 448 tracking using the same 224-trained head. The restored fraction divides the gain at 448 by that gap. We compute it only for positive gaps. Each of 4,000 bootstrap draws resamples 1,000 images with replacement and keeps all predictions for each source together. The seed is 4132. Paired SE uses the sample SD of the image-level differences divided by the square root of 1,000. The intervals are conditional on the frozen model and heads. The row-only and column-only comparisons share the same native condition. The interaction is joint minus row-only minus column-only plus native.

The runner checks the native head digests, model file, phase tensors and native tracking against the pinned results. It compares native features before and after each resolution's edits bit for bit. Packing verifies that all test rows and targets match and recomputes every tracking mean and SE from the saved predictions.

## Offline replay

With NumPy installed, from the repository root run

```bash
p4=project_code/src/experiments/rope/p4_offsets
r=results/runs/oxford_pets/rope_scale
scratch=$(mktemp -d)
OPENBLAS_NUM_THREADS=1 python "$p4/scale_report.py" "$r" "$scratch/replay"
# Optional figure with Matplotlib
python "$p4/scale_plot.py" "$scratch/replay"
```

The only input required is [predictions.npz](predictions.npz). Each array is indexed by source, placement (top, bottom, left, right), readout (pooled, CLS) and coordinate (row, column). The suffix h224 or h448 identifies the head training resolution. No images are included.

## Rerun the A100 experiment

Use a private Linux scratch directory. The [manifest](manifest.json) records the environment and hashes. Use Python 3.11 with the interpreter printed by `bash "$p4/prepare_env.sh" "$scratch"`. Set `inputs` to the directory containing the timm `vit_base_patch16_rope_224.naver_in1k` model.safetensors saved as base.safetensors. Its SHA-256 is checked before loading. The following commands use upstream for the main repository remote and extract only the pinned suite, records and heads into scratch.

```bash
git fetch upstream refs/pull/14/head
mkdir -p "$scratch/suite"
git archive 8b0173ac051c34f8ced2d2a8b86e37c172422a3b project_code/src/dense_prediction results/runs/oxford_pets/dense_prediction | tar -x -C "$scratch/suite"
export PYTHONPATH="$scratch/suite/project_code/src:$PWD/project_code/src"
export DENSE_DATA="$scratch/pets"
python -m experiments.rope.p4_offsets.scale_run "$inputs" "$scratch/scale"
OPENBLAS_NUM_THREADS=1 python "$p4/scale_report.py" "$scratch/scale" "$scratch/report" --from-gpu
```

The suite downloads and verifies the two Pet archives. Completed conditions resume from the same output directory if the manifest is unchanged. Use a fresh output directory after a source or input change.
