# Does the result require ordinary RoPE after block 8?

We added this check after seeing the first six ViT-B scores in WINDOW.md.
Ordinary attention in blocks 9–11 might compensate for an edit to CLS in
6–8. Repeat all eight combinations through block 11, with 0–5 still off.
The first endpoint is now the model without any RoPE, the other is from_6.
The segmentation tap still precedes block 11. Do not equate removing the
rotations in one term with deleting the token or all of its information.

Recheck frozen-head mIoU on the same Pets test set using uncached, ordinary
model calls with the adapter. Verify the 6–8 versions of the eight
conditions against the original fast path, including identical per-image
confusion vectors. Also compare classification using repack rows 16000
through 20095, disjoint by index from those used by the routing experiments
to date. Run both windows on all 4096 rows, no tuning or filtering. Check
the distribution of classes and byte overlap with earlier rows. Report
paired intervals and keep these results separate from full ImageNet.
