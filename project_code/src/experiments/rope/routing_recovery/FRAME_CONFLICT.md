# Confirm the opposing-reference effect

The first 384 translated test images suggested the frozen CLS and mean
readouts can move in opposite directions under conflicting references.
Use the other 384 images (3072–3455 of the seeded test permutation) for
the first opposing-reference test on those images. The same images have
already appeared in other tests including ordinary ±2 translations.
Do not pool the two samples to select or revise the contrast.

Use ±3 along each axis (edge to edge), neutral background. Primary
endpoint is signed displacement as a percentage of the real move,
averaged over axes within each image. Compare ordinary recovery and
the opposing-reference variant. Report row and column separately too.
Check for positive pooled and negative CLS displacement on each model.
Test whether the result changes under the new recovery-specific readout.
Use the same head across the four interventions for each comparison.

Repeat the phase intervention for only one direction at a time. For
the CLS query alone take only the CLS output row with shifted phases.
For patches attending to CLS alone take only the shifted patch rows.
Keep the CLS self-score identical in both computations. Both directions
are evaluated at the actual tokens entering each layer, so later
interaction remains possible. Report paired effects and the departure
from the sum of the two separate shifts. Use all heads after block 5
up to the readout and leave values unchanged.
