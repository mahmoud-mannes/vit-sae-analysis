# RoPE recovery through patch routing and CLS attention

[Results and figure](../../../../../results/runs/imagenet1k_val/rope_interventions/routing_recovery/README.md) · [RB-7 reference](../../../../../results/runs/imagenet1k_val/rope_interventions/rb7/rb7_report.md)

This is a standalone follow-up to RB-7 part d on the Naver ViT-S and ViT-B checkpoints. The same six heads per model are used throughout. The question is whether restoring the spatial similarity metric and restoring downstream performance favor the same part of attention.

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

The test recomputes the 224-pixel task contrasts and paired 95% intervals from per-image counts. The full test file also checks attention identities on synthetic inputs. It needs the model stack, including timm, PyTorch, SciPy, Pillow, safetensors and PyArrow. Neither check downloads data. To redraw the figure with Matplotlib, run `figure.py` with the published results directory as the working directory.

## Replay the experiment

Use a fresh private working directory on Linux with a CUDA GPU. The recorded run used one A100 PCIe 40 GB, Python 3.10.12, torch 2.7.0 and torchvision 0.22.0 with CUDA 12.8. See [the environment record](../../../../../results/runs/imagenet1k_val/rope_interventions/routing_recovery/environment.json). Provide the base Python stack including requests. The runner installs ten additional packages from hash-pinned Linux wheels in a temporary local directory. This isolates timm 1.0.29 and the other run dependencies from the repository environment.

From the repository root, use an executable scratch filesystem with at least 4.3 GB free and at least 32 GB free RAM. The following copies the scripts into a private folder. Change the scratch location if /dev/shm is mounted noexec.

```bash
umask 077
work=$(mktemp -d /dev/shm/rope-routing.XXXXXXXX)
cp -R project_code/src/experiments/rope/routing_recovery/. "$work/"
cd "$work"
bash run.sh
```

The runner checks source hashes, dependency versions, model and dataset digests, and GPU availability. It writes model files under inputs/, checkpoints and logs under results/, and the summary CSVs and paired.npz in the working directory. Copy the outputs to durable storage before releasing a temporary node. The runner skips completed stages on restart. Use a clean directory for changed code, hardware or environment. An interrupted audit needs a fresh audit directory to ensure a new fit. Cross-machine numerical equivalence has not been established.

The two timm checkpoints and one ImageNet repack validation shard are pinned in fetch.py. pets.py and matched_data.py verify the Oxford archives and construct deterministic subsets. The runner checks both generated ZIPs. Use the data in accordance with the source dataset terms. Each experiment is a separate script process with local imports. Run the stages through run.sh to keep the attention overrides and data selection isolated.

## Study design

* [Protocol](PROTOCOL.md) covers the primary 768-image segmentation comparison, classification, head search and resolution sweep. [PLAN.md](PLAN.md) records the preceding pilot referenced by the coordinate probe. The earlier RB-0 reproduction is outside this runner.
* [Matched-content follow-up](ADAPTIVE.md) describes the additional 384-image edge test and shuffled-patch SSDC diagnostic. [Same-input follow-up](BRIDGE.md) tests the ordering on fresh shuffles and reruns the task measurements in the same forward passes as SSDC.
* dose.py runs virtual CLS shifts and geometry.py computes coordinate diagnostics. dense.py fits the readouts and ranks head pairs on development images. transfer.py and confirm.py run classification and held-out segmentation. matched.py compares identical annotated pixels in different positions. audit.py refits both readouts. spatial.py and bridge.py compute the spatial comparisons.
* stats.py, extra_stats.py and profiles.py regenerate the tables from a full run. validate.py checks splits, control identities, source digests and a second calculation of primary effects. export_pairs.py produces the compact paired task arrays used by the CPU tests.

The numerical experiment scripts are retained in their executed form for source-hash verification. The repository runner adds final validation and export of paired measurements. CODE.sha256 covers the distributed scripts, protocols and pinned dependencies. After intentionally modifying a source file, review its diff and regenerate the manifest from the same file list with `cut -c67- CODE.sha256 | xargs sha256sum > CODE.new && mv CODE.new CODE.sha256` in a clean copy.
