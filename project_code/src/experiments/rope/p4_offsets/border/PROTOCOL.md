# Do finite image boundaries supply a usable vertical reference?

**Proposed before launch · Naver ViT-B · 224 px · primary axis y**

The [completed 5k test](https://github.com/mahmoud-mannes/vit-sae-analysis/pull/10) replaced conditional patch choice in every block of the intact model. Top-1 fell by 2.58, 3.92 and 2.30 percentage points on B, S and reg1-gap. On B the frozen row probe scored 34.60% intact, 28.72% with the intact-fit tables and 13.27% in ordinary recovery. The new question concerns the 28.72% condition. That score still includes native prefix interactions.

## 1. Remove the remaining direct phase cues

Keep blocks 0–11 active. Use the saved intact-fit tables from 512 Pets training images, unchanged across arms and placements. At each layer, write P for the matrix of unrotated scaled patch dot products and B for the sum of the signed row and column lookups. Patch choice is softmax(P + B) over patch keys only. Values stay unchanged.

In the **tables-only** arm, compute a patch's weight on CLS as sigmoid(C − logsumexp(P)), where C is its unrotated logit for CLS. Compute the whole CLS query row, including its self-score, with unrotated keys. Mix CLS and patch values using those weights. No rotated query, key or score enters this arm. Keep B out of the gate denominator. This isolates the effect of signed offsets on conditional patch choice. The prefix token can still relay information acquired at earlier layers.

| Arm | Question |
|---|---|
| Native intact and all rotations off | Do the positive and permutation-invariant controls behave as expected? |
| Intact-fit tables, both prefix interactions native | Can we reproduce the published 28.72% row readout? |
| Tables only, both prefix interactions unrotated | Does a signed relative rule on the finite grid preserve row information? |
| Tables only, column offsets only | Does the row signal disappear when the model cannot see relative row? |
| Zero tables, both prefix interactions unrotated | Does this implementation reproduce all-off? |

Use independent patch shuffles per image on the existing 1,000-example spatial split. Score the existing frozen row and column probes on the normalized input to block 11. This sees edits through block 10. Use no patch indices in the head input, no absolute embeddings or coordinate channels, no padding cues tied to target slots and no wrapping. Verify shuffled labels refer to destination slots. Check that the zero-table arm matches all-off and that joint permutation and relabeling work as expected. Stop on a failed implementation check.

**Evidence for row information.** Use the proportion of correct patches per image. Require tables-only to exceed both 1/14 chance and column-only by more than three SEs for their respective contrasts. Check the all-off and column-only row nulls against chance. Investigate unexpected above-chance nulls before interpreting anything. This tests whether finite relative geometry suffices for transferable row information under these controls. Decodability alone cannot establish that the model uses a particular border feature for localization.

## 2. Test whether the outer rows matter for tracking

Use the frozen intact-trained pooled placement head as primary. Track the same 8 × 8 thumbnail on a 14 × 14 canvas at ±1 patch vertically, top-left coordinates (2,3) and (4,3). Both placements leave rows 0, 1, 12 and 13 entirely background. The standard ±2 layout in localize.py would put image content on one comparison row. Verify identical patch multisets, neutral background and no cropping. These placement images stay unshuffled.

For each source image define movement M = 14 × (predicted y at lower placement − predicted y at upper placement) / 2 for normalized predictions. Positive one is full tracking. Record absolute center error, side accuracy, horizontal drift, frozen CLS movement and the horizontal counterpart separately. Require positive movement above three SEs for both intact and tables-only, with all-off near zero, before interpreting losses. If this fails, report the readout limitation.

Use the 192 development images for scaling and checks. Freeze the choices before scoring the 768 previously studied translation images. These results are exploratory. Confirm on a disjoint translation sample once the suite and split are pinned. If the suite overlaps, label it a replication on shared images.

**Primary edit.** Reverse only the row lookup Bᵣ(d) → Bᵣ(−d) in blocks 6–8, keeping the intact-fit tables active elsewhere. Use all heads. Restrict the affected queries to outer rows 0 and 13 versus inner rows 1 and 12. Each arm changes 28 background queries and leaves all keys available. Repeat with column reversal as the wrong-axis control. Describe the inner arm as one row in, not the center.

**Match perturbation size.** For each edited layer and head compute the RMS L2 change in its value-weighted output over affected queries on the development pairs, relative to a locally unedited calculation on the same incoming tokens. Attenuate the larger edit to the smaller change by interpolating head outputs. Calibrate in layer order, freeze scales before evaluation, and record zero-change heads. Report held-out RMS ratios, attention total variation, and changes after output projection and residual addition. Flag a mismatch over 5% in aggregate head-output RMS per layer as inconclusive for the matched claim. Report the unscaled comparison separately. The 5% tolerance is a proposed implementation check.

## 3. Test whether restoring border features rescues tracking

Start from a common impaired run with row signs reversed at **all** queries in 6–8. Save the unflipped tables-only residual stream after block 8 for each image at both placements. Restore one set of patch residuals, leaving CLS untouched, and run the remaining blocks. The donor conditions are outer rows from the same placement, inner rows from the same placement, and outer rows from the opposite placement of the same image. Include the impaired run and an identity copy. Record donor update norms and repeat with matched update magnitudes as a sensitivity check.

Require the global flip to reduce movement and the same-placement outer patch to improve it relative to the impaired run. Otherwise the term rescue is unwarranted. Measure the same contrasts after blocks 6 and 7 only as secondary timing checks. Inspect changes in untouched interior tokens to assess whether the effect propagates beyond the copied sites.

## 4. Fix the reading before evaluation

One image supplies one paired difference, with both placements kept together. For a difference vector d use SE = sample SD(d) / √n. A pass requires mean(d) > 3 × SE in the predicted direction. Report estimates, SEs and paired 95% image bootstrap intervals with 4,000 resamples, seed 4132. Never count patches, placements or heads as independent images.

For the **functional boundary claim**, after the controls above pass, require all three comparisons on the primary vertical readout, using the same images.

1. M(inner flip) − M(outer flip) > 3 paired SE. Also verify that the outer flip actually reduces tracking versus no edit.
2. M(same-placement outer restoration) − M(same-placement inner restoration) > 3 paired SE.
3. M(same-placement outer restoration) − M(opposite-placement outer restoration) > 3 paired SE.

Report each separately. A positive probe alone supports a positional signal. An edit effect without both restoration contrasts leaves the mechanism unresolved. If the wrong-axis manipulation performs similarly, withhold the directional interpretation. The adjacent-row comparison cannot establish that the edge is the only source of absolute position in the native network.

Only after the pilot, check the corresponding edits under native RoPE, Naver S and reg1-gap, then the shared frozen box-center x/y and segmentation evaluator. Preserve the shared evaluator's coordinate conventions and report the register separately from CLS. Keep recovery as a secondary comparison. No refits, resolution sweep or new GPU runs are part of this draft.
