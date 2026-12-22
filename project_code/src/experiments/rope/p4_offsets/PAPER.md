# P4 controls fixed before the A100 runs

Follow the team's requested comparison at 224 pixels. The primary task is the model's own top-1 accuracy on the ordered 5,000 official ILSVRC validation images in RB-0. The 1,000 repack images for SSDC and frozen position probes never replace that split. Position measurements can run independently while the official images are unavailable.

## Design

- Baseline, floor and window are intact, all-off, and RoPE from block 6. Require agreement on those three anchors for each model before interpreting that metric. Report individual correctness mismatches and absolute top-1 difference. Allow at most 0.1 percentage points (five net hits in 5,000) and absolute SSDC difference at most 0.001 for the RB-0 batch shuffle. Retain the exact-match and 0.000002 checks as diagnostics.
- In every head of blocks 6–8, compare none, row, column, both, scrambled, sign-flipped and symmetric. Keep both prefix interactions intact. Reversing signs maps each signed offset d to −d on both axes. Symmetrizing averages each pair B(d), B(−d), retaining magnitude and axis preference. This can still distinguish horizontal from vertical offsets. Scrambling permutes nonzero magnitudes and preserves signs.
- Repeat none and both in 6–11 with early RoPE off. Estimate those tables on ordinary recovery. Replace patch choice by both in **0–11** of the normal model with a separate fit under intact RoPE. Use the same 512 training images as Phase 1. Classification reads through block 11. Position and SSDC read its normalized input so they cannot see an edit in block 11 itself.
- Fit the existing exact, row and column linear probes once on intact features per model. Use repack rows 6072–6871 (600 fit, 200 validation), per-image shuffling, seed 917412 for train shuffling, probe seed 0. Keep all three probes frozen. Test on the same 1,000 per-image shuffled SSDC examples across conditions. No refitting on edited features.
- For selected heads keep the original two held-out halves and eight random groups matched per block. Run the full classification anchor checks independently of the spatial results. Do not derive any classification ranking from the repack.

## Reading

For each model compute (both − none) / (window − none) on original 5k top-1. If window − none is nonpositive, leave it undefined. Compare both against scrambled and sign-flipped separately using sample SD of paired per-image correctness differences divided by √5000. Require each difference to be strictly greater than three paired SE, including when SE is zero.

- Below one third gives no support, from one third up to two thirds gives partial support.
- At or above two thirds, both control comparisons must also pass. A high fraction failing either test is inconclusive for the specific mechanism.
- Only call the tables explanatory across models if all three independently pass. Never pool models or substitute an auxiliary metric. The symmetric arm measures the incremental contribution of signed direction. If it performs equally well, qualify any claim that direction matters.

A frozen probe is a test of transfer. Failure of that probe cannot establish the absence of positional information.
