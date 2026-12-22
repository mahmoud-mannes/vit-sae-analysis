# Proposed reading before the shared box-centre run

This is a draft for the team. No new images have been scored. The 768-image pilot motivated both tests. Pin the evaluator commit, checkpoint, head, coordinate convention, translation pairs and image IDs before running. Check IDs against the pilot and training/dev sets. Use held-out sources disjoint from the pilot for confirmation. Report any overlap separately as a repeat on shared images.

Use the intact-trained frozen pooled box-centre y head at 224 px. Pair upper and lower placements of the same content, with both edited regions blank in both placements. Divide predicted y displacement by the signed true displacement and multiply by 100. Average within source before comparing arms. A score of 100 tracks the full movement. Zero indicates no response. Negative values indicate reversal. Preserve the suite's coordinate convention. Reject a zero target displacement.

For each contrast require mean > 3 × sample SD / √n, where n counts independent source images. Report all contrasts and 95% paired bootstrap intervals with 4,000 resamples and seed 4132. Check positive native tracking and near-zero all-off movement on exact patch translations. Check identity copies. If these controls fail or the suite lacks equivalent placements, record the mismatch and leave the affected claim unresolved.

## Native reg1-gap, primary edge replication

Keep both prefix interactions native. Reflect row phase for conditional patch choice in blocks 6–8 only. Compare rows 0 and 13 against the same 28 blank middle sites as the revised pilot, then repeat against rows 1 and 12 when blank. Match head-output changes layer by layer on development images only. Require held-out aggregate RMS ratios ≤1.05 per layer. Repeat the same edits on column phase as an axis control.

Let M be mean signed movement. Require every difference below to clear the paired threshold.

1. Clean M minus outer-flip M, and middle-flip M minus outer-flip M.
2. Clean M minus global row-flip M.
3. After the global flip, restore clean residuals after block 8. Same-placement outer copy M must beat the unpatched global flip, same-placement middle copy and opposite-placement outer copy separately.
4. The excess outer penalty over the middle must be larger for row reflection than for column reflection.

If only the middle comparison passes, limit the result to that contrast. Require the same tests against the adjacent rows to claim an advantage specific to the outermost rows. Record donor-size-matched copies as a sensitivity check. Report native B and S separately.

## Fixed-table ViT-B, directional tracking

Use intact-fit signed tables everywhere with both prefix directions and competing scores unrotated. Compare unchanged tables, row signs reversed in all heads at every query in blocks 6–8 and column signs reversed in the same locations. Require positive clean and column-flip movement, negative row-flip movement and both clean minus row and column minus row above three paired SE. Test signs against zero with the same threshold. Report the three per-image sign patterns descriptively. Keep S and reg1-gap separate.

A pass supports a directional effect on this frozen readout. It cannot identify an outer-row mechanism or establish why ImageNet accuracy recovers. Segmentation and other readouts remain secondary.
