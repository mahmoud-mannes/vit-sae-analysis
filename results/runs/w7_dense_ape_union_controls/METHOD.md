# Reproducing the W7 single-axis control correction

The starting point is [PR #18 at 29b7430](https://github.com/mahmoud-mannes/vit-sae-analysis/commit/29b74307551e6be65d323d3ce0431832c50aad90). The original 15 summaries, predictions and W7 code stay in place. This follow-up changes which latents the single-axis matched controls can select. It does not change the SAE, the positional edit, its size, or the frozen readout.

## Selection rule

1. Read the row, column and both-axis positional feature sets for each model and SAE. Confirm that the combined set equals the union. The original matched sampler excluded the target set only. Flag a draw if any of its IDs occur in the full union. This decision uses IDs alone.
2. Recompute firing rates and activation mass on the same 200 shuffled training images, using the original ordering, batches and seed. Check that the unmodified sampler reproduces all five historical draws before scoring a replacement. The files under [matching](matching/) contain per-latent statistics and calibration row IDs.
3. Run the original W7 matcher with the target IDs in their original order and all IDs outside the union in dictionary order. The sampler standardizes log firing rate and log absolute activation mass on the eligible candidates. For each target it samples from up to ten nearest unused neighbours, with seed 0. It first searches the nearest 30 and widens the search if all 30 are taken. Keep the **same draw index**. Replace the entire flagged draw. Retain a clean draw and its saved predictions even if the restricted sampler would have selected different IDs.
4. Use the replacement for both versions of draw 0. Score the five plain draws where affected and the error-preserving draw 0 where affected. No new random seed or extra error-preserving draw was introduced.

The 193 overlapping draws include 40 instances of draw 0. This yields 233 reruns. Seven plain single-axis draws and all 120 both-axis matched conditions are reused. The uniform controls were never part of this matched-control correction.

The [matching audit](tables/matching.csv) compares both draws using the same scale. For each target and its matched latent, take the Euclidean distance in the two log statistics, each divided by its standard deviation outside the union. Average over targets within a draw. Smaller values mean closer matches. The distance can increase when a close neighbour is excluded.

## CPU replay

Run these commands from the repository root with NumPy installed. The replay independently samples in the original dictionary using an eligibility mask and checks all 200 historical and final single-axis draws. It also verifies the target and calibration IDs, feature exclusions, output hashes, original and new source rows, targets, class pixel counts, and estimates and standard errors for all corrected conditions. For exact reproduction use the [recorded environment](../w7_dense_ape/provenance/versions.txt), including NumPy 2.4.6.

```bash
(cd results/runs/w7_dense_ape_union_controls && sha256sum -c --quiet results.sha256)
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python project_code/src/experiments/rope/w7_union_replay.py --tables /tmp/w7-union-tables
python -m pytest -q tests/test_w7_union_controls.py
```

The tests additionally require pytest. The replay writes to the checked-in table directory if `--tables` is omitted. The corrected files are integrated with original files by [index.csv](tables/index.csv). Paths in this index are relative to the repository root. Paths to the new arrays inside the ten correction JSONs are relative to this directory.

The [full contrasts table](tables/contrasts.csv) covers all 29 metrics for each of 360 matched conditions. A control difference is the matched score minus the corresponding positional edit. A change is the new control score minus the historical control. The two positional edits used for the plain and error-preserving comparisons are `pos_zero` and `pos_zero_err`, respectively. Interpret each sign in the direction of its metric.

Uncertainty is paired across images. mIoU uses 2,000 paired bootstrap resamples with seed 0. The placement and box-centre SEs use per-source differences. In [pooled_tracking.csv](tables/pooled_tracking.csv) the plain comparison averages the five draws within each source before taking an SE. The error-preserving comparison uses one draw. These SEs do not quantify uncertainty over different random seeds.

## How to read the placement comparisons

Tracking is 100 times the predicted displacement along the movement axis divided by the true displacement. For each source, we also compute the absolute error as `abs(tracking - 100)` before averaging over draws. This penalizes overshoot. In the pooled table, `absolute_error_change` is the corrected control error minus the original control error. Negative values indicate an improvement.

The [adjusted comparison](tables/adjusted_specificity.csv) asks whether the row edit hurts vertical tracking more than the column edit after allowing for their different matched controls. For each vertical move, subtract the column cost from the row cost. For each horizontal move, subtract the row cost from the column cost. We compute these differences for each image before taking the mean and paired SE.

- The tracking cost is the matched control score minus the positional edit score.
- The absolute error cost is the positional edit error minus the matched control error.

Positive differences on both measures favour the predicted axis effect. These comparisons are post hoc. The axes can share features and have different target counts. The same test images appear in multiple configurations.

## GPU rerun

Use the [original W7 environment and preflight](../w7_dense_ape/REPRODUCE.md) through the model weight checks. Keep the same `DENSE_DATA`, `W7_SAE_DIR` and `W7_SEL_DIR` paths. This invokes only the restricted matched controls.

```bash
export HF_HUB_OFFLINE=1
OUT=$(mktemp -d)
python project_code/src/experiments/rope/w7_union_controls.py --output "$OUT"
python project_code/src/experiments/rope/w7_union_replay.py --input "$OUT" --tables "$OUT/tables"
```

Use the same output path to resume an interrupted run. After each completed condition the runner saves the NPZ and atomically updates its JSON with the file digest. It checks existing plans and file hashes before skipping completed conditions. Test pair identities and labels come from the original full Pets split. The new runs use the same 3,669 segmentation images, 3,662 valid boxes and 1,000 placement sources.
