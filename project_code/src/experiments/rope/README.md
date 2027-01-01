# RoPE interventions

Scripts for the rotary-embedding experiments, W1-A to W7 in the order they were run. The main
script of each stage (`w1a_sae_reanalysis.py`, `w1b_floor_measurement.py`, and the first script of
W2 to W6 in the table) is a notebook exported to a plain script, with `# ---- cell N ----` lines
marking the original cells; the others were written as scripts. The outputs of the runs used in the
paper are in `results/runs/imagenet1k_val/rope_interventions/`.

Run everything from one working directory, stage by stage. Each stage writes to `./<stage>_output/`,
and the helper scripts of a stage read and extend that directory, so `w1b_dinov3_rerun.py` expects
`w1a_output/` and `w1b_output/`, the E1.2 scripts write into `w1b_output/`, and the verify scripts
read `w4_output/` to `w6_output/`. `w2_perblock_gate.py` writes to `./perblock_out/` (or `$OUT_DIR`).

Setup: one H100, timm 1.0.29, PyTorch 2.10. W1-B and E1.2 ran in fp16 through the repo loaders'
`half=True`; W2 onwards ran in float32, and W2 checks that the two agree to within 0.0001 on all four
models. W1-A reads JSON only and needs no GPU. SSDC and probes use 1,000 ImageNet-1k validation
images, the W5 attention statistics 64, and the W6 accuracy runs 5,000. From W2 on, every RoPE model
is loaded with `load_rope(input_size=224)`, including DINOv3 and reg1-gap, whose native input is 256;
W5 and W6 also evaluate at 320. In W1-B and the first E1.2 runs DINOv3 ran on its native 256 grid,
and `w1b_supplementary.py` and `e12_dinov3_224.py` repeat it at 224. W7 ran later on two H100s with
PyTorch 2.14 (same timm), in float32 at 224; its outputs are in `rope_interventions/w7/`.

| Script | What it measures |
| --- | --- |
| `w1a_sae_reanalysis.py` | re-analysis of the committed SAE feature ablations: immediate drop, reconstruction artifact, dose invariance |
| `w1b_floor_measurement.py` | SSDC floors with the positional signal removed, APE and RoPE |
| `w1b_dinov3_rerun.py` | DINOv3 floor through `load_rope` on the native grid, merged into the W1-B output |
| `w1b_supplementary.py` | DINOv3 floor on the 224 grid; DINOv1 permutation-seed variance |
| `e12_bootstrap.py` | image-bootstrap SD of SSDC under RPI |
| `e12_seed_variance.py` | RPI permutation-seed SD of SSDC |
| `e12_dinov3_224.py` | both of the above for DINOv3 on the 224 grid |
| `w2_rotary_plane_masking.py` | all planes off, one axis off, random plane sets |
| `w2_perblock_gate.py` | checks for the per-block override that W3 uses |
| `w2_probe_protocol_ablation.py` | probe protocol variants on naver |
| `w3_window_masking.py` | prefix, suffix and middle windows; one-axis windows |
| `w3_rerun_ape_floor.py`, `w3_merge_ape_floor.py`, `w3_refresh_csvs.py` | APE floor re-run and merge into the W3 output |
| `w4_head_masking.py` | per-head carrying (stage A), top-k vs random (B), rebuilding (C), axis by head (D) |
| `w5_generality_extrapolation.py` | stages A to D on five checkpoints, 320 extrapolation, attention statistics |
| `w6_accuracy_and_noise.py` | rebuilder vs ordinary-head accuracy with paired SE, SSDC and probe noise, stage B draws |
| `w4_verify.py`, `w5_verify.py`, `w6_verify.py` | post-hoc checks recomputed from the JSON outputs |
| `w7_controls_rope.py` | every head's rotations off in blocks 6-11, in the intact model and after the 0-5 window, with per-image correctness; shuffled rotations against identity; probes by distance to the image border, with and without patch-to-prefix attention |
| `w7_controls_ape.py` | APE feature edits at block 2, with and without the SAE error: matched random latents, mean ablation, same-patch and other-patch swaps, embedding zeroed or permuted; probes at blocks 2, 6 and 11; DeiT-III baseline |
| `w7_dense_ape.py` | the same W7 APE interventions scored with frozen Oxford-IIIT Pet heads or ADE20K scene heads; no ImageNet readouts |
| `w7_merge_reruns.py` | merges the reg1-gap and SAM runs that machine restarts split into several files |
| `w7_tables.py` | CSV tables behind the paper's W7 figures and appendix tables, plus the patching tables from `causal_followups/` |

Rankings: carrying importance is the normalized SSDC loss at block 4 with one head's rotations off
in every block. Rebuilding importance is the SSDC loss at block 11 with rotations off in blocks 0-5
and one head's rotations held off in blocks 6-11, against the same window with all heads restored.

## Notes

- Images come from `experiments.common.load_imagenet`, which tries the gated `ILSVRC/imagenet-1k`
  split and falls back to the `benjamin-paine/imagenet-1k-256x256` repack. Every committed output
  from W1-A to W6 was produced from the repack. The repack is stored at 256×256, so the gated split gives slightly
  different numbers; to match the committed outputs, pass
  `dataset_id="benjamin-paine/imagenet-1k-256x256"` to `load_imagenet`.
- W1-A reads `results/runs/SAE_20k_images_analysis/original_results/feature_ablation_residual.json`
  and `second_seed/feature_ablation_residual_second_seed.json`. Its committed output was regenerated
  with this script and matches the original run in every number.
- W3: the first run lost the APE floor on a bookkeeping line (`range(None)` for a model with no
  rotary planes). `w3_window_masking.py` is the fixed version; the committed W3 output has the floor
  from `w3_rerun_ape_floor.py` merged in.
- W5 part E rebuilds q, k and v including rope and the separate q/k/v biases of reg1-gap, and gates
  the rebuild against the attention module's own output.
- W6 part A uses `predict_paired`, which is `predict()` plus per-image correctness, so arms scored
  on the same images get a paired SE.
- W7 loaded the gated `ILSVRC/imagenet-1k` split rather than the repack, so its absolute accuracies are
  2-6 points above W6's on the same arms. The effects agree: the top rebuilder costs 4.30, 5.74 and 7.62
  points after the 0-5 window on naver ViT-B, reg1-gap and naver ViT-S, against 4.40, 5.82 and 8.76 in W6.
- W7 file names carry a tag: `R12` for the all-heads and shuffled-rotation runs, `C3` for the border and
  prefix runs. The files the paper uses are `w7rope_R12_naver_2026-09-24T17-54-52Z.json`,
  `w7rope_R12_small_2026-09-24T22-49-53Z.json` (the 17-54-52 run stopped one condition short), the two
  `*_MERGED.json` files, and one file per model for everything else. Both W7 scripts save after every
  condition, and `W7_ONLY=<cond,...>` reruns named conditions. For reg1-gap and SAM a rerun overwrote the
  per-image files of the earlier arms, so paired errors exist only for the rerun conditions.
- SAM was later re-screened with a retrained SAE, which leaves 24 positional features instead of 33.
  `w7ape_sam_2026-09-25T18-42-10Z.json` is the W7 APE run with that set and is the SAM file the paper
  uses; `perimage/ape_sam_correct.npz` now holds its per-image correctness for every arm. The earlier
  SAM files (`w7ape_sam_2026-09-24*`, `2026-09-25T01*`, `T04*` and `w7ape_sam_MERGED.json`) used the
  33-feature set and are kept for the record.
- `w7_controls_ape.py` needs the SAE weights, which are not in the repository: set `W7_SAE_DIR` to the
  directory with `SAE_residual_APE_2_TOP64*.pt`. The positional feature lists are read from
  `results/runs/SAE_20k_images_analysis/`.
- `w7_dense_ape.py` reuses the W7 APE condition constructors and the dense suite's frozen heads. Notebook use from `project_code/src`:
  ```python
  from experiments.rope.w7_dense_ape import run_model
  pet_result = run_model("sam", dataset="pets", resolution=224)
  pilot_result = run_model("sam", dataset="pets", resolution=224, pilot=True)
  row_result = run_model("sam", dataset="pets", resolution=224, axis="row")
  column_result = run_model("sam", dataset="pets", resolution=224, axis="column")
  scene_result = run_model("sam", dataset="ade20k", resolution=224, axis="both")
  ```
  Pilot mode caps each evaluation task at 1,000 test images by default, including
  Pet segmentation, box-centre and placement (and ADE20K scene parsing). Set
  `pilot_images` to choose another cap. Full-split evaluation remains the default;
  the JSON records pilot settings and the actual number of images scored per condition.
  It accepts `supervised`, `dino`, `augreg`, `sam`, and `deit3`. `axis` may be `both`, `row`, or `column`; row/column select the corresponding feature in each position's stored pair, using `load_top_features`. Resolution may be 224, 320, or 448. It uses exact-resolution heads when present (224 and 448 in this checkout); otherwise it carries the 224 head and records that fact (currently the 320 case). Dense data use `DENSE_DATA` / `ADE_DATA`; W7 SAE checkpoints still use `W7_SAE_DIR`. Set `output_dir` in `run_model()` or `W7_DENSE_OUTPUT` (the older `W7_DENSE_OUT` is also accepted) to choose the output folder. Each run writes a JSON summary and per-condition NPZ arrays. Filenames and JSON fields identify the dataset, model, resolution, axis, and run variant; for example, `pets_sam_224_row_pilot_500.json` and `pets_sam_224_row_full.json`. Matched-random latent statistics come from a seeded subset of the dense training split, not ImageNet. `W7_ONLY` selects named conditions, while the intact baseline is always included for paired comparisons.

### Why placement's same-position control moves groups of four

For the Pet **placement** task, each source pet is copied onto the canvas in four places: two row positions and two column positions. The suite batches those four views together, in the same order, for each pet.

W7's `pos_resample_samepos_err` control is meant to borrow a feature activation from a *different source image at the same patch slot*. For example, Pet A's top-left placement should borrow top-left-slot activations from Pet B. If we simply move one batch item over, Pet A's top-left view can instead borrow from Pet A's next placement. That changes the control: it mixes placements of the same pet instead of matching a slot across different pets.

The dense runner therefore moves whole four-view groups. Pet A's four placement views borrow from Pet B's four views in the matching order, preserving each patch slot while changing the source pet. This special batching rule applies only to the same-position resampling control; it does not change the other W7 interventions.

The dense JSON summary names each condition and describes what was changed. Each metric is written with separate `estimate`, `standard_error`, and `unit` fields. `paired_vs_intact` states that it reports intact minus condition; matched-control comparisons state which random and positional arms were subtracted.

- Relative to the scripts as run, only these were changed: file names, the source-root path
  (now taken from the file location), a local `HF_HOME` default, the clone-fallback URL (now
  `None`, since the scripts sit inside the repo), W1-A's input paths, and some log wording. For W7:
  the file names (were `w7_reviewer_controls_*.py`), the APE script's location (moved into this
  folder, with its source-root path adjusted), the default SAE directory, and the header comments;
  the output folder was renamed to `w7/` and the run logs were dropped.

## Rebuttal runs (RB-0 to RB-9)

The November runs for the ICLR rebuttal are notebooks in `rebuttal/`, each with its executed copy, and
their outputs are in `results/runs/imagenet1k_val/rope_interventions/rb0/` to `rb9/`. Each notebook
writes to `./<run>_output/` and checks the earlier outputs it builds on by sha256.

Setup: one H100, PyTorch 2.10.0+cu128 with cuDNN 9.10.2, timm 1.0.29, in float32. SSDC and probes use
1,000 images of the repack and top-1 uses 5,000 images of the gated ILSVRC split. RB-1 and RB-1b are
the exception: they compare cuDNN versions and TF32 settings to explain why the September ViT-S
numbers moved. RB-0 is the single-head run repeated under cuDNN 9.10.2, the version that matches the
September numerics.

| Notebook | What it measures |
| --- | --- |
| `Paper5_W8_Single_Head_Controls` (RB-0) | single-head rebuilding controls; the reference the later runs are checked against |
| `Paper5_RB1_Drift_Check` | ViT-S drift under free GPU memory, TF32, cuDNN flags and load order |
| `Paper5_RB1b_cuDNN_Check` | patch embedding under cuDNN 9.10.2 and 9.26 |
| `Paper5_RB2_Axis_Map` | row and column axis of single heads |
| `Paper5_RB3_Intact_Shuffle_Null` | single heads in the intact model, with shuffled rotations, and against random head sets |
| `Paper5_RB4_Mixed_RoPE` | mixed-frequency RoPE: single-head axis map and top-1 |
| `Paper5_RB5_Key_Block` | windows 0-3, 0-5 and 0-7: is the top rebuilder a fixed head or the first block after the window |
| `Paper5_RB6_Shared_Erasure` | positional component of the residual stream erased at block 4 (APE also block 2), encoding left on |
| `Paper5_RB7_Generality` | 320 input, ViT-L, the Qwen2-VL vision encoder, a block-matched null for the top SSDC heads, attention statistics |
| `Paper5_RB8_AllBlock_Erasure` | the erasure at the input of every block at once |
| `Paper5_RB9_AllSites_Erasure` | the erasure before attention and before the MLP of every block, and after the last block |

Notes:

- Not committed, for size: the fit files of RB-6, RB-8 and RB-9, and the cuDNN logs and patch-embedding
  tensors of RB-1 and RB-1b.
- After the runs, comments were tidied, and names, machine paths and the host name were removed from
  the notebooks and outputs. The sha256 values in the notebooks were updated to match the committed
  files. Nothing else in the code or the numbers changed.

## Erasure ladder

[P2](p2_erasure/README.md) makes RB-9's every-site erasure stronger step by step and reads the top-1
cost at the first step that brings the leftover position under the criterion.

## Patch routing and CLS attention

The [routing recovery follow-up](routing_recovery/README.md) separates patch mixing from the
CLS weight in the six RB-7 heads on Naver ViT-S and ViT-B. It compares SSDC, ImageNet
classification and a frozen Oxford-IIIT Pet segmentation readout, with paired image-level
checks and [results](../../../../results/runs/imagenet1k_val/rope_interventions/routing_recovery/README.md).


## W7 dense decomposition

`w7_dense_decomposition.py` runs the W7 APE controls with frozen Pet or ADE20K
heads and adds two sets of interventions. The default `axis="both"` selects the
union of the W7 row and column features. The existing `row` and `column` options
remain available. There are no separate row/column mean decompositions.

### What is measured

At the input of block 2, let `e = x - SAE.decode(z)` and let `r'` be the
reconstruction after zeroing the selected positional latents. The patch arms
start from `r'` and add the original error on prefix tokens in every arm.
The original W7 `pos_zero` also removes prefix error, so it differs from
`patch_none`. The full-error reference is `pos_zero_err`.

| Condition | Patch correction |
| --- | --- |
| `patch_error_perm` | Restore the full error after shuffling patch slots within each image |
| `patch_none` | None |
| `patch_global` | Mean error over training images and patches |
| `patch_image` | Mean error over patches of the current evaluation image |
| `patch_other_image` | Mean error from a different evaluation source image |
| `patch_position` | Training mean error for each patch slot |
| `patch_position_perm` | The same training position means, assigned to shuffled slots |
| `patch_image_position` | Current image mean plus the centered training position mean |


`patch_error_perm` zeroes the same positional latents as `pos_zero_err` and
restores the original prefix error. It permutes complete patch-error vectors
within each image, using the same seeded permutation across images. This
preserves each image's set of error vectors while changing their patch
alignment. The paired contrast `pos_zero_err minus patch_error_perm` measures
the effect of alignment. A difference may reflect local content alignment or
spatial information. The shuffle alone cannot distinguish them.
Global and position means are estimated together on a seeded subset of the
natural training split, without labels. The default is 1,000 images.
`decomposition_images` controls this independently of the evaluation pilot.
Image means are deliberately computed on the image being evaluated. The donor
control rotates sources within each batch. For Pet placement it rotates
complete four-view groups and keeps the view index fixed. Placement image means
are computed per view. Training means come from natural images, including when
scoring placement canvases.

The position permutation is fixed across images. `seed` controls it and the
embedding permutation. The embedding arms `embed_mean` and `embed_centered`
respectively retain the mean patch PE and the patch PE minus that mean.
`embed_zero` and `embed_perm` operate on the effective patch grid after
interpolation. Prefix embeddings are preserved. At higher resolutions this
permutation need not equal a permutation of the original 224px table.

A benefit from the correctly assigned position mean over its permutation
supports a role for spatial assignment under this intervention. The means may
also encode dataset priors. A small difference does not establish that all
remaining error is non-spatial. Donor contrasts and their standard errors are
conditional on the batch assignment.

### Notebook use

Set paths **before importing** the runner. The SAE checkpoints are external.
Point `W7_SAE_DIR` at the directory containing the `SAE_residual_APE_2_*.pt`
files. Selectivity JSONs are read from the repository results directory by
default; set `W7_SEL_DIR` if they live elsewhere. Keep their original
subdirectory structure.

```python
import os, sys
sys.path.insert(0, "/content/vit-sae-analysis/project_code/src")  # adjust to checkout
os.environ["W7_SAE_DIR"] = "/content/drive/MyDrive/SAE_Models"  # adjust
# os.environ["W7_SEL_DIR"] = "/path/to/SAE_20k_images_analysis"
from experiments.rope.w7_dense_decomposition import run_model, run_models

result = run_model("supervised", axis="both", pilot=True, pilot_images=500,
                   output_dir="/content/w7_decomposition")
```

Defaults run all four W7 SAE configurations. Choose `dataset="ade20k"` for
scene mIoU and pixel accuracy. Pets reports segmentation, box centre and
placement. `resolution` accepts 224, 320 and 448. The runner uses the matching
frozen head when available and otherwise records the 224px fallback.
`data_root` overrides the data location. Without it, `DENSE_DATA` and
`ADE_DATA` select the Pet and ADE20K caches. Data may download on first use.

Other options include `sae_configs=[(64, 5)]`, `batch_size`,
`placement_limit`, `latent_stat_images` (default 200), `decomposition_images`
(default 1,000), `seed` and `conditions` (a list of base condition names).
`intact` is always included. Omit `pilot=True` for the full evaluation.
`run_models(models=["supervised", "dino", "augreg", "sam", "deit3"], ...)`
runs several models. Each condition prints its progress and elapsed time.

For a shell launcher from the repository root

```bash
PYTHONPATH=project_code/src python -m experiments.rope.run_w7_dense_decomposition \
  --models supervised dino augreg sam deit3 --axis both --dataset pets \
  --resolution 224 --pilot --pilot-images 500 --output-dir ./w7_decomposition
```

### Outputs

Set `output_dir` or `W7_DECOMPOSITION_OUTPUT` to choose the output folder.
Each model writes a readable JSON summary and per-condition NPZ arrays under
`outputs/`. Filenames include dataset, model, resolution, axis, pilot/full
mode and a protocol signature. The JSON records calibration rows, SAE paths,
head digest, metric estimates and standard errors, paired contrasts and array
paths. Contrast names state the subtraction order. A rerun with the same
settings overwrites those outputs.

### Smoke tests

From the repository root, run the following in a Colab cell with the repo
checked out. The first command needs PyTorch and makes no downloads.

```python
!python tests/smoke_w7_decomposition.py
```

The optional architecture check uses installed `transformers` and `timm`
with random weights and checks PE edits at 224 and 320px.

```python
!python tests/smoke_w7_decomposition.py --architectures
```

For a small real run, set the paths above and export them to the subprocess.
This loads the actual model, SAE and frozen head and scores eight images.
It may download the backbone or dataset on first use.

```python
!python tests/smoke_w7_decomposition.py --real --model supervised --images 8 --output /content/w7_smoke
```

A failure prints the condition and Python traceback. Check the missing path,
GPU memory or traceback before starting a full run. The synthetic runner test
also checks JSON output and paired contrasts with the repo dependencies installed.

```python
!python tests/test_w7_decomposition_runner.py
```


An offline integration smoke test also runs a small random ViT and SAE through
the real Pet and ADE20K scoring paths with synthetic data. It requires the
repository's model libraries and downloads no weights.

```python
!python tests/smoke_w7_decomposition_integration.py
```


### Removing PE before the SAE edit

The suite also runs `embed_zero_pos_zero` and `embed_zero_pos_zero_err`.
Both zero the input patch positional embeddings, then zero the same selected
block-2 SAE latents used in the intact-PE run. The first passes the edited
SAE reconstruction downstream. The second adds back the SAE error computed
from that very same no-PE block-2 activation. Prefix tokens follow the
corresponding W7 plain or error-preserving edit.

The selected feature indices come from the existing intact-model selectivity
files. Their activations may change or remain active when PE is removed.

The JSON includes paired `embed_zero_pos_zero_err minus embed_zero_pos_zero`
and comparisons with `embed_zero`. It also compares `pos_zero_err` with
`embed_zero_pos_zero_err`. The first contrast measures error restoration
under no PE. Compare it with `pos_zero_err minus pos_zero` for the PE-present
case. Both error-restoration contrasts include prefix error. A difference can
reflect changes in the no-PE activation distribution as well as PE-dependent
processing. These conditions alone do not identify positional content in the error.

### W7 positional sufficiency

`w7_dense_sufficiency` tests whether selected block-2 SAE contributions can
recover dense-task performance after removing the input patch positional
embeddings. This is a same-image restoration experiment. The intact run supplies
the target activations, so it requires an intact donor pass for each input.

```python
import os
os.environ["W7_SAE_DIR"] = "/path/to/SAE_Models"  # set before importing W7
# os.environ["W7_SEL_DIR"] = "/path/to/SAE_20k_images_analysis"
from experiments.rope.w7_dense_sufficiency import run_model

result = run_model("supervised", axis="both", pilot=True, pilot_images=500,
                   output_dir="./w7_sufficiency")
```

Omit `pilot=True` for the full evaluation. Choose `axis="row"` or
`axis="column"` to restore the corresponding selected features. Each axis uses
its own feature list and matched control. The default runs all four W7 SAE
configurations. Use `sae_configs=[(64, 5)]` for one. Other options include
`dataset="ade20k"`, `resolution` (224, 320 or 448), `data_root`,
`batch_size`, `placement_limit`, `latent_stat_images` and `seed`.
The frozen head must match the backbone. Its actual resolution is recorded,
including when the suite falls back to a 224px head.

The five conditions are

- `intact` uses the original model.
- `embed_zero` removes patch PE at the input and preserves prefix embeddings.
- `restore_positional` transfers the selected intact SAE latent values from
  the same input into the no-PE residual at block 2.
- `restore_matched_random` does the same for a non-positional feature set
  matched using W7 firing-rate and activation-mass statistics on training images.
- `restore_positional_shuffled` permutes the intact positional targets across
  patch slots within each input before transferring them. The same seeded
  permutation is used for all features and inputs.

For selected features S, the edited patch residual is
`x_noPE + (z_intact[S] - z_noPE[S]) @ W_dec[S]`. The subtraction removes
the recipient's existing selected decoder contributions before adding the
targets. Other contributions, the no-PE reconstruction error and prefix tokens
are preserved. The shuffled condition permutes targets, not the whole residual
or the correction. The experiment measures a targeted intervention using intact
activations as an oracle. It does not establish that the model can generate those
activations without PE. There is no magnitude sweep.

Set `output_dir` or `W7_SUFFICIENCY_OUTPUT` to choose the destination. Each
model writes an indented JSON summary and per-condition NPZ arrays under
`outputs/`. Filenames include model, dataset, resolution, axis and pilot/full
mode. The JSON records the selected and matched feature indices, training
calibration rows, checkpoint and head provenance, paired contrasts and the RMS
L2 correction per patch. The correction statistic pools scored patches across
tasks, including repeated placement views. Matched draws use `matched_draw=0`
by default; choose 0 through 4 for another W7 draw. Set paths before importing
the runner because W7 reads its path settings on import.

### Sufficiency smoke tests

From the repository root, run these in a notebook shell cell or terminal

```bash
python tests/smoke_w7_sufficiency.py
python tests/smoke_w7_sufficiency_integration.py
```

The first checks feature selection, the correction formula, hook cleanup and
randomly initialized timm and Transformers models. The second exercises the
dense scoring and JSON paths on synthetic Pet and ADE20K data, including all
three axes for Pets. These tests download no model weights.

For a small real run, set `W7_SAE_DIR` and, if needed, `W7_SEL_DIR` in the
shell environment, then run

```bash
python tests/smoke_w7_sufficiency.py --real --model supervised --axis row --images 8 --output ./w7_smoke
```

In Colab, use `!python ...` from the repo root and set the environment variables
in Python before launching the command. The real test uses one SAE configuration
and may download the backbone or data. Failures print a traceback. Run
`--axis column` or `--axis both` to check those choices on your actual files.

### W7 ImageNet sufficiency

The separate ImageNet runner uses the same five interventions as dense
sufficiency. It uses each model's native ImageNet classifier and needs no dense
heads. DINO's W7 checkpoint has no ImageNet classifier, so its top-1 is marked
unavailable. SSDC and position probes still run for DINO.

```python
import os
os.environ["W7_SAE_DIR"] = "/path/to/SAE_Models"  # set before importing W7
# os.environ["W7_SEL_DIR"] = "/path/to/SAE_20k_images_analysis"
from experiments.rope.w7_imagenet_sufficiency import run_model

result = run_model("supervised", axis="both", pilot=True, pilot_images=100)
```

Omit `pilot=True` for the full run. `axis` accepts `both`, `row` or
`column`. The default uses all four W7 SAE configurations. To limit an initial
test, pass `sae_configs=[(64, 5)]`, `probe_layers=[2, 6, 11]` and
`probe_passes=2`. `run_models([...], **kwargs)` runs several models.

The native top-1 readout uses unpermuted validation images. Defaults follow
W7's per-model accuracy sample counts, with no accuracy for DINO. Override
`accuracy_images`, `ssdc_images`, `probe_images` and
`latent_stat_images` independently. Pilot mode caps the first three counts,
leaving the matching calibration unchanged. The first N images of the W7
ImageNet validation stream are used. The loader may fall back to the W7
ungated mirror and prints which source it loaded.

SSDC uses W7's batch-shared random patch permutation and Manhattan distance at
every block. The intact donor and no-PE recipient receive the same permutation.
Only the recipient contributes to the measurements. Exact-index, row and
column linear probes read attention inputs, excluding prefix tokens. Images
are split 60/20/20, normalization is fitted on training images, and validation
accuracy selects each probe's epoch before test scoring. Pre-intervention
probe results are reused from `embed_zero`.

The runner preprocesses images once per model and collects SSDC and probe
activations in one RPI pass per condition. Probe fitting can be expensive when
all layers and SAE configurations are enabled. Temporary float32 image and
float16 activation arrays use disk space. Set `cache_dir` to an existing
directory with enough space if the system temporary directory is small.
Temporary arrays are removed after the run. At 224px, 5,000 preprocessed
images and 1,000 probe images across 12 ViT-B layers require roughly 6.6 GB
before filesystem overhead.

Results default to
`results/runs/imagenet1k_val/rope_interventions/w7_sufficiency/`.
Set `output_dir` or `W7_IMAGENET_SUFFICIENCY_OUTPUT` to override it.
Each JSON contains top-1 percentages and standard errors, layerwise SSDC,
probe test accuracies and validation histories, paired contrasts, feature
indices and RMS correction magnitudes. Top-1 correctness and labels are saved
in per-condition NPZ files under `outputs/`. Probe accuracies and their
differences are fractions. Top-1 differences are percentage points. Filenames
include model, resolution, axis, mode and a protocol signature.

From the repository root, the offline smoke test uses small random models and
synthetic images

```bash
python tests/smoke_w7_imagenet_sufficiency.py
```

It checks preprocessing, paired RPI, all five conditions, layerwise readouts,
JSON output and a headless timm model. A real run requires the SAE files and
ImageNet access. For a short real check, use the notebook example above with
one SAE and a few probe layers.

### Spatial feature necessity and sufficiency probes

Two entry points test location-specific effects on ImageNet position decoding.

```python
import os
os.environ["W7_SAE_DIR"] = "/path/to/SAE_Models"  # before importing W7
# os.environ["W7_SEL_DIR"] = "/path/to/SAE_20k_images_analysis"
from experiments.rope.w7_spatial_necessity import run_model as necessity
from experiments.rope.w7_spatial_sufficiency import run_model as sufficiency

# Start with a bounded smoke pilot.
result = necessity("supervised", pilot=True, pilot_images=100, pair_limit=4)
# sufficiency("supervised", pilot=True, pilot_images=100, pair_limit=4)
```

Full runs default to 1,000 probe images, the supervised model is selected in
the example, and the default SAE is top-64/5x. Set `number_images` for full
runs, `sae_configs=[(64, 5), (96, 5)]` for multiple SAEs, and
`probe_layer`, `probe_passes`, `probe_batch_size`, `batch_size`,
`calibration_images`, `seed`, `device` or `cache_dir` as needed.
Pilot mode replaces `number_images` with `pilot_images`. Calibration uses
a separate initial 200 validation-stream images by default. The next images
are split 60/20/20 by image for probe training, validation and testing.
`pair_limit=None` tests all distinct row-feature/column-feature pairs.
A positive limit samples pairs reproducibly with `seed`; single-feature
conditions still run for all identifiable features. Full sweeps can require
many probe fits and substantial GPU time. Temporary image and activation
arrays use disk space.

The W7 selectivity JSON supplies unique row and column feature IDs. Mean
intact activations on calibration images under RPI determine each feature's
preferred row or column. Tied maxima are recorded and excluded from localized
comparisons. A shared row/column ID is recorded; pairing a feature with itself
is excluded. Feature IDs need not correspond one-to-one with grid locations.

Necessity subtracts the selected decoder contributions from block-2 patch
residuals, preserving the remaining residual and prefix tokens. Sufficiency
zeros input patch PE and transfers the selected intact contributions from the
same input at block 2, subtracting the recipient's selected contributions first.
The donor and recipient share the RPI permutation. Both suites test individual
features, row–column pairs and W7 firing/mass-matched random features outside
the selected union. Sufficiency also shuffles donor patch targets for each pair.

The main probe is a linear 196-class patch-index classifier at 224px
(the grid follows the chosen resolution).
Each condition trains a fresh probe and also evaluates the intact-trained
probe with its original normalization. Refitting measures remaining linear
decodability; the fixed probe measures compatibility with the intact readout.
The intervention is at block 2; the default probe reads attention input at
block 2. Set `probe_layer` to a later block to test downstream persistence.

Outputs default to
`results/runs/imagenet1k_val/rope_interventions/w7_spatial_necessity/` and
`.../w7_spatial_sufficiency/`. Override with `output_dir` or
`W7_SPATIAL_PROBE_OUTPUT`. JSONs contain feature profiles, single-feature
specificity, pair results and averages. The `outputs/` NPZs contain confusion
matrices with true patch indices on rows and predicted indices on columns.
All spatial scores are accuracy fractions. Necessity uses intact minus ablated
accuracy; sufficiency uses restored minus no-PE accuracy. Row and column
specificity compare the target line with other lines. Intersection beyond axes
is the target cell minus the other cells in its row and column, plus the mean
of cells outside both. Factorial interaction uses pair effect minus both
single-feature effects. These are descriptive contrasts, averaged equally over
tested pairs. They do not establish a unique intersection computation.
The saved aggregate matrices do not supply paired image-level confidence
intervals. Matched controls use one W7 draw per SAE.

Run the offline tests from the repo root

```bash
python tests/smoke_w7_spatial_probes.py
```
