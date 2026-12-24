# Reproduce W7 on Oxford-IIIT Pet

The experiment used [commit 810f230](https://github.com/mahmoud-mannes/vit-sae-analysis/commit/810f230be53b53148b261d68d44ff57f15fb37c8) on `APE-W7-dense`, including the fixes for same-position donors and file naming. Run commands from the repository root.

## Check the saved results on CPU

Python and NumPy suffice. The scripts read the existing JSON summaries, per-image arrays and reference scores. No checkpoints, dataset downloads or GPU are required for replay.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python project_code/src/experiments/rope/w7_dense_replay.py
python project_code/src/experiments/rope/w7_dense_tables.py --output /tmp/w7-pets-tables
```

The first command verifies the [SHA-256 inventory](provenance/results.sha256), row identities, paired targets, task counts, all four SAE configurations, matched draws, frozen head digests and identity conditions. It recomputes all 61,335 estimates and differences with their standard errors from the 885 NPZs. It reports discrepancies from the existing 224 px intact references separately. We observed a maximum replay difference below 0.000001 points and a maximum intact difference below 0.005 points for mIoU and the four tracking scores.

The second command rebuilds the [six CSV tables](tables/). Omitting `--output` writes to the checked-in table directory. The CSVs use eight significant digits. For mIoU, the scripts pool confusion counts over all pixels and bootstrap images 2,000 times with NumPy seed 0. For movement and box-centre scores, they compute standard errors across source images. Every comparison uses the same source images in both arms. The residual, axis and absolute-error comparisons are follow-up analyses.

## Rerun the experiment on a GPU

The original run used one A100 PCIe 40 GB, Python 3.11, PyTorch 2.10.0+cu128 and cuDNN 9.10.2. Use a fresh environment with the [recorded packages](provenance/versions.txt). The team supplies the 20 block-2 SAE checkpoints separately. Put those files directly in `SAE_Models/` at the repository root with the names in [sae.sha256](provenance/sae.sha256). The repository supplies selectivity files and frozen heads.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
P=results/runs/w7_dense_ape/provenance
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r "$P/versions.txt"
python -m pip check
sha256sum -c "$P/sae.sha256"
export PYTHONPATH="$PWD/project_code/src"
export DENSE_DATA="$PWD/pets" HF_HOME="$PWD/cache/huggingface"
export W7_SAE_DIR="$PWD/SAE_Models"
export W7_SEL_DIR="$PWD/results/runs/SAE_20k_images_analysis"
export W7_DENSE_OUTPUT="$(mktemp -d)"
export HF_HUB_DISABLE_XET=1 TORCH_FORCE_WEIGHTS_ONLY_LOAD=1
export OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=4 OMP_NUM_THREADS=4
unset W7_ONLY
python - <<'PY'
from dense_prediction import pets, backbones
pets.load()
for name in ("supervised", "dino", "augreg", "sam", "deit3"):
    backbones.load_backbone(name, device="cpu", size=224)
PY
sha256sum -c "$P/inputs.sha256"
sha256sum -c "$P/model_hashes.txt"
```

The initial load downloads Oxford-IIIT Pet and the public backbones. The exact [backbone revisions](provenance/model_revisions.tsv) and weight digests record what the original run used. Check the hashes before proceeding. The following loop reproduces the launcher's calls to [run_model](../../../project_code/src/experiments/rope/w7_dense_ape.py) in a separate output directory.

```bash
export HF_HUB_OFFLINE=1
python - <<'PY'
from experiments.rope.w7_dense_ape import run_model
for name in ("supervised", "dino", "augreg", "sam", "deit3"):
    for axis in ("both", "row", "column"):
        result = run_model(name, dataset="pets", resolution=224, axis=axis,
                           latent_stat_images=200, pilot=False)
        assert not result["skipped_saes"] and len(result["conditions"]) == 59
        print(result["result_file"])
PY
```

The 200 calibration images come from the training split, using seed 20260908 and the runner's batch-shared random patch permutation. Natural tasks use batches of 64. Placement uses 16 source images per full batch, each with four placements. Same-position resampling takes all four corresponding placements from a different source image.

The published NPZ files retain the original bytes. In the JSON files, paths to the temporary GPU workspace have been replaced by repository-relative paths. Resolve model checkpoints relative to the indicated external `SAE_Models/` directory. A fresh run will have different absolute paths and timings. The published hashes identify these particular artifacts.
