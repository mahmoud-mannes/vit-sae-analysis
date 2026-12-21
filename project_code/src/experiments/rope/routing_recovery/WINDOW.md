# Which attention changes account for recovery in blocks 6–8?

The earlier sweep implicated blocks 6–8 in the gain from starting RoPE at
block 6 instead of 9. This follow-up uses the same two Naver checkpoints
and examples as ONSET.md. This choice is data informed. The primary outcome
is frozen-head mIoU on the full 3,669-image Oxford-IIIT Pet test split.
The question concerns that gain, with blocks 0–5 off and 9–11 on.

## Protocol fixed before running

Vary both axes together. In every head in blocks 6, 7 and 8, compute each
decision from the incoming tokens, with or without rotations.

* M controls how a patch splits its non-CLS attention among patches.
* G controls the fraction a patch gives CLS, including the competition from
  all patch scores in the softmax denominator.
* R controls the CLS query's distribution over all keys.

Run all eight combinations. Endpoints use native attention with RoPE off or
on in those three blocks. Verify them against from_9 and from_6. Compare
each component alone to off and its removal to all on. Also compare M and
G with R left on, as in the original six-head study. A component can have
different effects depending on the others. Do not add individual effects.
Report raw scores even if a hybrid falls outside the two endpoints.

As controls, refit the linear head for each main condition using the
original training split and penalty. With early RoPE intact, run the
normal model and remove each component alone or all three. Record the
same ImageNet repack top-1, exact and axial probes, independent SSDC and
RB-0 SSDC as the previous sweep. No model or split is tuned on these scores.

## Head and block localization

Remove M alone or all three terms one block at a time, then in equal
fractions of the 36 (B) or 18 (S) heads. Rank by RB-0 cost_b11 inside
blocks 6–8 or by the drop from removing M in individual heads on the
first 384 training images used in the readout fit. No test images enter
either ranking. Compare the first sixth, third and half for both rankings.
At one third, also compare eight seeded samples matched to the M ranking's
per-block head counts. The samples can include selected heads. Repeat the
original RB-7 six on both axes as a bridge, retaining S's block 9 head.
The bridge thus has a different window and is reported separately.

Use paired image resampling with the existing 4,000 seeded draws for mIoU
and top-1 contrasts. Interpret intervals conditionally on the fitted models
and selected sets. These are descriptive follow-ups on reused examples.
