# RoPE recovery, patch choice and the weight a patch gives CLS

## Phase 1 · Location, patch scores and the CLS reference

Read the [report](../../../../../results/runs/imagenet1k_val/rope_interventions/routing_recovery/FRAME.md),
[design](FRAME.md), [refit protocol](FRAME_REFIT.md) and
[directional check](FRAME_CONFLICT.md). To rebuild all seven tables on CPU
from the repository root, run

```bash
src="$PWD/project_code/src/experiments/rope/routing_recovery"
(
    cd results/runs/imagenet1k_val/rope_interventions/routing_recovery
    python "$src/frame_stats.py" --from-pairs
    python "$src/frame_plot.py"  # optional, needs Matplotlib
)
python -m pytest -q tests/test_rope_frame.py -k 'not mechanics'
```

For a GPU replay, use the private copy below and run `bash run.sh frame`
instead of `bash run.sh baselines`. This needs 3.8 GB of free scratch
and only the Pet archives and the two verified checkpoints. The four
stages save one file per completed condition or group, with source hashes
for restarts. Run in a fresh directory if a dependency changes.

1. `frame_run.py` trains the intact readouts and runs the eight
   combinations in the short and full windows. The ordinary recovery
   result is shared by the two windows.
2. `frame_extra.py` splits the score change into three parts, separates
   patch and CLS phases, and varies the distance to the frame.
3. `frame_refit.py` trains new readouts on each condition and tests
   whether they transfer to different distances.
4. `frame_conflict.py` shifts the two CLS directions independently
   on a second set of source images.

The backbone tap is the normalized input to block 11 in all four stages.
The computation ends there for these readouts. `full_off` therefore
disables RoPE in all blocks that affect these measurements. In the public
archive, arrays ending in `test`, `dev` or `original` have axes image,
placement (up, down, left, right), readout (pooled, CLS) and coordinate
(row, column). The natural-image predictions replace placement with target
type (centroid, box). Only the new translation experiments use artificial
canvases. All binary mIoUs use the unmodified images.

## All heads and both axes

See the [results](../../../../../results/runs/imagenet1k_val/rope_interventions/routing_recovery/WINDOW.md),
[initial design](WINDOW.md) and [extension through block 11](WINDOW_CHECK.md).
Use `bash run.sh window` in a private copy as described below. The full
replay needs no earlier outputs. To regenerate just the four tables on CPU
from the repository root, run

```bash
src="$PWD/project_code/src/experiments/rope/routing_recovery"
(
    cd results/runs/imagenet1k_val/rope_interventions/routing_recovery
    python "$src/window_stats.py" --from-pairs
    python "$src/window_plot.py"  # optional, requires matplotlib
)
python -m pytest -q tests/test_rope_window.py -k 'not attention'
```

For another frozen downstream evaluator, use the same eval-mode FP32
requirements as `rope_condition` below. In a fresh process with this
directory first on the Python path, wrap the evaluator's ordinary call.

```python
from window_edit import window

with window(backbone, "base", "gr"):
    scores = evaluate(backbone)
```

The letters name the terms that **keep their RoPE**. Use `m` for how
patches split attention among patches, `g` for the weight a patch gives
CLS, and `r` for the distribution read by CLS. Choose `off`, `m`, `g`,
`r`, `mg`, `mr`, `gr` or `mgr`. The default window leaves blocks 0–5 off
and 9–11 on, changing all heads in blocks 6–8. Pass `early_on=True` to
keep 0–5 on. To change every block after 5, use
`from window_check import through_last` and replace `window` with
`through_last` in the example. Only then does `off` mean no RoPE anywhere.

## Earlier comparisons

[Normal, off and delayed RoPE](../../../../../results/runs/imagenet1k_val/rope_interventions/routing_recovery/BASELINES.md) · [Worked attention example](../../../../../results/runs/imagenet1k_val/rope_interventions/routing_recovery/README.md#what-did-we-change) · [RB-7 reference](../../../../../results/runs/imagenet1k_val/rope_interventions/rb7/rb7_report.md)

Start with the ordinary forward pass. The baseline suite keeps the input images, weights, feature tap and segmentation head fixed. It changes which blocks use RoPE. `normal` uses all 12, `off` uses none, `from_5` uses 5–11 and `from_6` uses 6–11. All four run every layer. None of these four changes individual heads.

## What the six-head intervention does

In the second comparison we change the attention of **patches reading CLS**. We leave the attention of CLS reading patches alone at each edit site. Each patch gives a fraction of its attention to CLS and divides the rest among the patches. We can preserve either decision while removing the influence of row rotation on the other one.

We use the six heads per model from RB-7 part d on Naver ViT-S and ViT-B. The [fixed-offset study](../../../../../results/runs/imagenet1k_val/rope_interventions/routing_recovery/FOLLOWUP.md) adds held-out position probes, pooled localization and two tests using the same relative bias.

For a patch query, C is its score for the CLS key. Z is the log-sum-exp of its patch scores. M is the average of patch values weighted by a softmax over patches alone. The head output is

```
alpha = sigmoid(C - Z)
output = alpha * V_cls + (1 - alpha) * M
```

In the recovery window blocks 0–5 receive no RoPE. In the selected heads we disable row rotation in patch-query interactions, then restore the terms named by the arm. The `cz` arm restores the CLS weight. The `m` arm restores the conditional patch mixture. Both use the current incoming states at each edited block. The `clean` arm leaves the selected heads unedited. The `none` arm disables row rotation there and restores nothing. The intact window retains early RoPE. Column edits exchange the axes.

## Check the published results on CPU

To rebuild all six baseline tables from the published measurements, run this from the repository root with NumPy. The plot also uses Matplotlib.

```bash
src="$PWD/project_code/src/experiments/rope/routing_recovery"
(
    cd results/runs/imagenet1k_val/rope_interventions/routing_recovery
    python "$src/onset_stats.py" --from-pairs
    python "$src/onset_plot.py"
)
python -m pytest -q tests/test_rope_onset.py -k 'not direction'
```

From the repository root, with NumPy and pytest installed, run

```bash
python -m pytest -q tests/test_rope_routing.py -k paired
```

The paired tests recompute contrasts and 95% intervals from per-image counts, including the position probes, localization, routing decompositions and resolution transfer. The full test file also checks attention identities on synthetic inputs. It needs the model stack, including timm, PyTorch, SciPy, Pillow, safetensors and PyArrow. Neither check downloads data. Run `figure.py` and `followup_plot.py` with the published results directory as the working directory to redraw the figures with Matplotlib.

## Replay the experiment

Use a fresh private working directory on Linux with a CUDA GPU. The recorded run used one A100 PCIe 40 GB, Python 3.10.12, torch 2.7.0 and torchvision 0.22.0 with CUDA 12.8. See [the environment record](../../../../../results/runs/imagenet1k_val/rope_interventions/routing_recovery/environment.json). Provide the base Python stack including requests. The runner installs ten additional packages from hash-pinned Linux wheels in a temporary local directory. This isolates timm 1.0.29 and the other run dependencies from the repository environment.

From the repository root, use an executable scratch filesystem with 4.5 GB free for baselines or window (6 GB for all suites together) and at least 32 GB free RAM. The following copies the scripts into a private folder. Change the scratch location if /dev/shm is mounted noexec.

```bash
umask 077
work=$(mktemp -d /dev/shm/rope-routing.XXXXXXXX)
cp -R project_code/src/experiments/rope/routing_recovery/. "$work/"
cd "$work"
bash run.sh baselines
```

`bash run.sh baselines` runs the [switch points](ONSET.md), [refit and block 5 checks](ONSET_CONTROL.md), [SSDC comparison with RB-0](ONSET_SHUFFLE.md) and [threshold check](ONSET_THRESHOLD.md) in order. It writes `onset_pairs.npz` and six `onset_*.csv` tables. `bash run.sh` or `bash run.sh original` runs the original eight stages. `bash run.sh followup` runs the eight follow-up stages. `bash run.sh all` runs all five suites in order. Start only one runner per directory, on an idle GPU.

The runner checks source hashes, dependency versions, model and dataset digests, and GPU availability. It writes model files under inputs/, checkpoints and logs under results/, and summary CSVs and paired arrays in the working directory. For an interruptible node, copy the scripts, results/ directory, logs, CSVs and `*.npz` outputs to durable storage regularly. To resume on matching hardware and software, restore the scripts and results/ together in a private directory and rerun the same command. The runner can refetch missing inputs and skips completed stages. Use a clean directory for changed code, hardware or environment. An interrupted original audit needs a fresh audit directory to ensure a new fit. Cross-machine numerical equivalence has not been established.

The two timm checkpoints and one ImageNet repack validation shard are pinned in fetch.py. pets.py, matched_data.py, fresh_pets.py and gate_data.py verify the Oxford archives and construct deterministic subsets. The runner checks the generated ZIPs. Use the data in accordance with the source dataset terms. Each experiment is a separate script process with local imports. Run the stages through run.sh to keep the attention overrides and data selection isolated.

## Use an external frozen evaluator

For the ordinary baselines use the same backbone and head throughout. Add this directory to `PYTHONPATH` and supply the team's evaluation function and loader. The adapters use `recovery_common.py` so the host evaluator can keep its own `common` import.

The [original Phase 1 snapshot](https://github.com/Ehdunhackme/vit-sae-analysis/tree/23ea471231cde731fb2163e766730a9495506ee9/project_code/src/experiments/rope/routing_recovery) records the pre-rename source hashes. Use that revision when verifying its raw GPU files. For fresh runs use the current manifest and a new scratch directory. Replaying the published tables from paired arrays works with either revision.

```python
import torch
from onset_eval import rope_condition

backbone.eval().float()
scores = {}
with torch.no_grad():
    for condition in ("normal", "off", "from_5", "from_6"):
        with rope_condition(backbone, "base", condition):
            scores[condition] = evaluate(backbone, frozen_head, loader)
```

Use `edit_6_m` and `edit_6_cz` to compare the two local restorations after the block 6 switch. The adapter also accepts the other keys listed in `onset_scores.csv`. The refit check used this adapter to reproduce all frozen Pet counts. A readout before block 11 and one after that block can behave differently.

Place this directory first on `PYTHONPATH` in an isolated process. Pass the actual timm backbone to the context manager, then call the evaluator normally. Use one head fitted on intact features for every arm. Freeze preprocessing, feature taps, threshold and image order. Disable feature caching across arms.

```python
import torch
from rb7_eval import routing

# backbone is the unwrapped, pretrained Naver ViT-B used by evaluate.
backbone.eval().float()
with torch.no_grad():
    for window in ("recover", "intact"):
        for arm in ("clean", "none", "m", "cz", "czm"):
            with routing(backbone, "base", arm, window=window, axis="row"):
                scores = evaluate(backbone, frozen_head, loader)
            save_scores(window, arm, scores)
```

The evaluator, head, loader and writer come from the downstream benchmark. Set `checkpoint="small"` for ViT-S. Use timm 1.0.29, one prefix token, square inputs, eager FP32 inference, no autocast, no attention mask and no concurrent edits. The context expects the ordinary timm block calls with a RoPE argument. It removes its hooks even on exceptions. Check that `czm` reconstructs `clean` within numerical tolerance before interpreting the contrast. The adapter audit compares ordinary forwards to the standalone implementation at 224, 320 and 448. Running a new dense benchmark still requires its own evaluator and readout.

## Study design

* [Protocol](PROTOCOL.md) covers the primary 768-image segmentation comparison, classification, head search and resolution sweep. [PLAN.md](PLAN.md) records the preceding pilot referenced by the coordinate probe. The earlier RB-0 reproduction is outside this runner.
* [Matched-content follow-up](ADAPTIVE.md) describes the additional 384-image edge test and shuffled-patch SSDC diagnostic. [Same-input follow-up](BRIDGE.md) tests the ordering on fresh shuffles and reruns the task measurements in the same forward passes as SSDC.
* dose.py runs virtual CLS shifts and geometry.py computes coordinate diagnostics. dense.py fits the readouts and ranks head pairs on development images. transfer.py and confirm.py run classification and held-out segmentation. matched.py compares identical annotated pixels in different positions. audit.py refits both readouts. spatial.py and bridge.py compute the spatial comparisons.
* stats.py, extra_stats.py and profiles.py regenerate the tables from a full run. validate.py checks splits, control identities, source digests and a second calculation of primary effects. export_pairs.py produces the compact paired task arrays used by the CPU tests.

## Follow-up stages

1. [Linear position probes](COORDINATES.md) score the same activations with fixed and separately refitted probes. [Pooled localization](LOCALIZATION.md) removes token indices from the readout.
2. [Local and distant keys](DISTANCE.md) partitions conditional attention. [Row-offset expansion](OFFSET.md) decomposes the change to the patch scores around fixed mean queries and keys.
3. `audit_followup.py` repeats seed 0 in a fresh process and tests `rb7_eval.py`. [The independent holdout](GATE.md) separates C, Z and M and tests a fixed signed offset against a finite-grid prediction. [Resolution transfer](SCALE.md) evaluates the same frozen readout at larger sizes. [Intact-model rescaling](INTACT.md) changes only the relative bias term inside otherwise native attention.
4. `validate_followup.py` checks input-byte overlap, split sizes, the audit, masks and centroid baselines. After it runs, `python followup_stats.py` needs only NumPy, the original scripts, protocols and saved results/. It writes the follow-up CSVs and `followup_pairs.npz`. The public paired arrays support the independent tests without any model files or images.

The numerical experiment scripts are retained in their executed form for source-hash verification. The repository runner adds final validation and export of paired measurements. CODE.sha256 covers the distributed scripts, protocols and pinned dependencies. After intentionally modifying a source file, review its diff and regenerate the manifest from the same file list with `cut -c67- CODE.sha256 | xargs sha256sum > CODE.new && mv CODE.new CODE.sha256` in a clean copy.
