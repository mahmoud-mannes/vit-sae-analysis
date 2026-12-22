# P4 | What reaches the classifier after block 8?

Decision fixed before scoring on the official 5,000. Naver ViT-B, 224 px, original model classifier. Under ordinary recovery RoPE is off in blocks 0–5 and on from block 6. The comparison arm removes rotation only when dividing patch attention among patch keys in 6–8. Both prefix interactions and the native computation of how much attention a patch gives CLS stay active. Both arms run ordinary blocks 9–11.

For each arm estimate the mean residual vector at each of 196 patch slots immediately after block 8. Use 1,024 separate validation images at zero-based indices [5000, 6024) in the same pinned source. No labels are used for estimation. Require no duplicate encoded image across the calibration and scoring sets. Keep consecutive halves as sensitivity checks.

Let A be normal recovery patch states, B the impaired states for the same image, and μA and μB the corresponding per-slot mean arrays. Save per-image correctness in the original order. At the block 8 output score

| Arm | Patch tokens | CLS |
|---|---|---|
| window | A | normal recovery |
| none | B | impaired |
| means | B + (μA − μB) | impaired |
| remainder | A − (μA − μB) | impaired |
| patches | A | impaired |
| cls | B | normal recovery |

Use the common denominator top-1(window) − top-1(none), previously 35.42 points. Define each fraction as the improvement over none divided by that denominator. Require both endpoint correctness arrays to match the previous 5k before reading the result. Undefined if the denominator is nonpositive. Support the proposed split when the remainder restores at least two thirds and the means restore strictly less than 10%. Report signed estimates, paired SEs and percentile intervals from 4,000 paired image resamples with seed 4132. Show the margins to both thresholds and flag uncertainty if intervals cross them. Do not change the rule after observing scores.

Secondary controls use each half separately, permute the mean shift across slots, replace the image-specific remainder by one from a different image, and separate the spatially constant part of the mean shift from its slot-varying part. Include the reverse direction by starting with the clean CLS. No secondary result changes the primary rule. Verify recombining the two patch corrections recovers A, and re-running the suffix reproduces both endpoints.

A slot mean can include average visual content and a shared offset across all slots. The remainder can contain image-dependent positional structure. A pass supports sufficiency of the image-specific remainder in this intervention. It cannot show that the remainder is pure content, that the means are pure coordinates, or that the residual stream carries no functional position.
