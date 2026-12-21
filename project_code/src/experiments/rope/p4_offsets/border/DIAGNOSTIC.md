# Exploratory prefix decomposition

Defined after seeing B and S tables-only row accuracy below chance. This analysis cannot replace the original decision or count as independent confirmation. Keep the same intact-fit tables, no training, per-image shuffles and the original frozen readouts. Use the same held-out examples as the boundary runs.

The old native-prefix and new unrotated-prefix conditions changed three terms at once. Evaluate all eight combinations of ordinary or unrotated scores for each of these, independently, in 0–11.

- C changes the logit between a patch query and the prefix key.
- Z changes the log sum of exponentiated patch logits competing with the prefix. It has no direct prefix phase.
- R changes the reverse direction, where the prefix query reads patch keys.

Gate = sigmoid(C − Z). The conditional patch distribution uses unrotated content scores plus intact-fit tables throughout. Values remain native. This isolates where direct phase cues can re-enter despite fixed conditional patch choice. A change can propagate through later blocks.

Require both endpoints to reproduce the full and zero-prefix-rotation references before interpreting. Report all arms, single-term additions and removals as paired contrasts. A high Z-only result would implicate a finite-grid signal from input-dependent relative scores in the normalizer. A high C-only result would implicate direct phase relative to the unrotated prefix. These results would concern transfer of an intact probe. Compare signed pooled and prefix movement on the separate unshuffled vertical pairs. Keep axis and model differences visible.
