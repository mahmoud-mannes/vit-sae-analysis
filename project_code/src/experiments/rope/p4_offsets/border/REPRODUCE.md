# Repeat the held-out translation experiment

The decisions in [PRELAUNCH.md](PRELAUNCH.md) and [REPLICATION.md](REPLICATION.md) were fixed in commit 636db8c before evaluation. The GPU runner is from 2f0b818. The shared dense suite was unavailable. This run uses the earlier frozen readouts and two separately identified provisional box readouts.

## Replay from the archive on CPU

From the root of the extracted archive, with NumPy and optionally Matplotlib installed, run

```bash
sha256sum -c --quiet SHA256SUMS
b=project_code/src/experiments/rope/p4_offsets/border
python "$b/replica_report.py" out replay
python "$b/replica_figure.py" replay
```

The replay reads a single paired prediction tensor per arm. The axes are image, placement (upper, lower), head (placement pool, placement prefix, natural-image box, translated box) and coordinate (y, x). Scores in effects.csv are percentages of actual movement or paired differences in points, except vertical_mae_patches. Use decision.json for the conjunction of required tests. The per-row above_3se field simply tests whether a quantity exceeds zero by three SE. The sign counts condition on a positive starting prediction for descriptive purposes only.

## Fresh A100 run in the full repository

Use Python 3.11 on Linux with a matching 40 GB A100 and LF sources. Set WORK to an empty, private scratch directory and OUT to a durable output directory. Use absolute paths. The source archives and model checkpoints need several GB of private space. Use the pinned interpreter printed by prepare_env.sh. The caller must have access to the Oxford Pets archives and the public model weights.

```bash
set -euo pipefail
umask 077
: "${WORK:?}" "${OUT:?}"
mkdir -p "$WORK/inputs" "$WORK/results" "$OUT"
p4=project_code/src/experiments/rope/p4_offsets
bash "$p4/prepare_env.sh" "$WORK"
py=$(echo "$WORK"/p4-env.*/venv/bin/python)
export PYTHONPATH="$PWD/project_code/src" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
(
  cd "$WORK"
  curl -fsSL --retry 3 -o inputs/reg1_gap.safetensors \
    https://huggingface.co/timm/vit_base_patch16_rope_reg1_gap_256.sbb_in1k/resolve/03acabbbf97c287ba7b0b3f29a04755f652eb5f0/model.safetensors
  PYTHONPATH="$PYTHONPATH/experiments/rope/routing_recovery:$PYTHONPATH" \
    "$py" -c "import fetch; fetch.fetch('base.safetensors'); fetch.fetch('small.safetensors')"
  "$py" -m experiments.rope.p4_offsets.border.replica_data
)
cp "$WORK/results/translation.json" "$OUT/"
export HF_HUB_OFFLINE=1
for m in reg1_gap naver small; do
  "$py" -m experiments.rope.p4_offsets.border.replicate "$m" --work "$WORK" --output "$OUT"
done
"$py" "$p4/border/replica_report.py" "$OUT" "$OUT-replay"
```

Resume with the same inputs and output directory by repeating the model loop. Each model locks the code, readout, data hashes and environment on first use. Checkpoints are written atomically. The archive includes all IDs, hashes, predictions, calibration coefficients, diagnostic arrays and fitted readout weights. It excludes raw images and backbone checkpoints.

## Interpretation

Use the placement pool head for the two primary questions. The frozen prefix readout is an auxiliary localization measurement. The residual swaps after block 8 allow the remaining layers to evolve normally. In the separate CLS-only substitutions, blocks 9 and 10 receive patch keys and/or values computed from saved clean trajectories, while the original flipped patch states are supplied at each step. Only CLS evolves under these substitutions. A key from one placement and value from another can break their normal correspondence. Report those combinations as diagnostics. Neither test measures classification.
