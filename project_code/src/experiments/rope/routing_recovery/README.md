# RoPE recovery through patch routing and CLS attention

[Results and figure](../../../../../results/runs/imagenet1k_val/rope_interventions/routing_recovery/README.md) · [RB-7 reference](../../../../../results/runs/imagenet1k_val/rope_interventions/rb7/rb7_report.md)

This is a standalone follow-up to RB-7 part d on the Naver ViT-S and ViT-B checkpoints. The same six heads per model are used throughout. The question is whether restoring the spatial similarity metric and restoring downstream performance favor the same part of attention. The [second study](../../../../../results/runs/imagenet1k_val/rope_interventions/routing_recovery/FOLLOWUP.md) adds held-out position probes, pooled localization and two distinct interventions derived from a single relative bias.

For a patch query, C is its score for the CLS key. Z is the log-sum-exp of its patch scores. M is the average of patch values weighted by a softmax over patches alone. The head output is

```
alpha = sigmoid(C - Z)
output = alpha * V_cls + (1 - alpha) * M
```

In the recovery window blocks 0–5 receive no RoPE. In the selected heads we disable row rotation in patch-query interactions, then restore the terms named by the arm. The `cz` arm restores the CLS weight. The `m` arm restores the conditional patch mixture. Both use the current incoming states at each edited block. The `clean` arm leaves the selected heads unedited. The `none` arm disables row rotation there and restores nothing. The intact window retains early RoPE. Column edits exchange the axes.

## Check the published results on CPU

From the repository root, with NumPy and pytest installed, run

```bash
python -m pytest -q tests/test_rope_routing.py -k paired
```

The paired tests recompute contrasts and 95% intervals from per-image counts, including the position probes, localization, routing decompositions and resolution transfer. The full test file also checks attention identities on synthetic inputs. It needs the model stack, including timm, PyTorch, SciPy, Pillow, safetensors and PyArrow. Neither check downloads data. Run `figure.py` and `followup_plot.py` with the published results directory as the working directory to redraw the figures with Matplotlib.

## Replay the experiment

Use a fresh private working directory on Linux with a CUDA GPU. The recorded run used one A100 PCIe 40 GB, Python 3.10.12, torch 2.7.0 and torchvision 0.22.0 with CUDA 12.8. See [the environment record](../../../../../results/runs/imagenet1k_val/rope_interventions/routing_recovery/environment.json). Provide the base Python stack including requests. The runner installs ten additional packages from hash-pinned Linux wheels in a temporary local directory. This isolates timm 1.0.29 and the other run dependencies from the repository environment.

From the repository root, use an executable scratch filesystem with at least 4.3 GB free and at least 32 GB free RAM. The following copies the scripts into a private folder. Change the scratch location if /dev/shm is mounted noexec.

```bash
umask 077
work=$(mktemp -d /dev/shm/rope-routing.XXXXXXXX)
cp -R project_code/src/experiments/rope/routing_recovery/. "$work/"
cd "$work"
bash run.sh followup
```

`bash run.sh` (or `bash run.sh original`) runs the original eight stages. `bash run.sh followup` runs the eight follow-up stages independently. `bash run.sh all` runs both in order. The two suites share pinned inputs. Start only one runner per directory, on an idle GPU.

The runner checks source hashes, dependency versions, model and dataset digests, and GPU availability. It writes model files under inputs/, checkpoints and logs under results/, and summary CSVs and paired arrays in the working directory. For an interruptible node, copy the scripts, results/ directory, logs, CSVs and `*.npz` outputs to durable storage regularly. To resume on matching hardware and software, restore the scripts and results/ together in a private directory and rerun the same command. The runner can refetch missing inputs and skips completed stages. Use a clean directory for changed code, hardware or environment. An interrupted original audit needs a fresh audit directory to ensure a new fit. Cross-machine numerical equivalence has not been established.

The two timm checkpoints and one ImageNet repack validation shard are pinned in fetch.py. pets.py, matched_data.py, fresh_pets.py and gate_data.py verify the Oxford archives and construct deterministic subsets. The runner checks the generated ZIPs. Use the data in accordance with the source dataset terms. Each experiment is a separate script process with local imports. Run the stages through run.sh to keep the attention overrides and data selection isolated.

## Use an external frozen evaluator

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
