# What part of conditional mixing matters for tasks?

This analysis was added after the first position-probe observations on ViT-S. The earlier radial analysis let a head recover either the amount of attention at each distance or the choice within distance groups. Here we ask how much task performance returns when row-dependent routing is restored only among nearby patches, only among distant patches, or only in the probability assigned to those two groups.

Use a fresh set of 768 Oxford test images (indices 1152–1919 of the same seed-11297 permutation) and 1,024 ImageNet repack validation images (rows 7072–8095). Keep the original readouts, selected six heads and recovery window. Freeze the foreground head and the mean-pooled centroid head trained on intact Oxford inputs. No search over checkpoint, heads or threshold. Report held-out segmentation and classification, plus the centroid diagnostic if it beats the constant reference. Independently replicate the M versus CZ task contrast here in both windows.

For each edited patch query keep the CLS mass clean. Divide patch keys into local (Euclidean distance ≤ 2, including self) and distant. Conditional attention over patches is given exactly by three components.

* The amount assigned locally, with the remainder assigned to distant patches.
* The conditional distribution within the local set.
* The conditional distribution within the distant set.

For comparison with the functional endpoints, evaluate the same eight combinations under the independent patch permutations of the 1,024-image probe transfer set. Record SSDC and the frozen seed-0 exact, row and column readouts. Use only the full aggregate for SSDC, with no patch-pair confidence intervals.

At each site recompute the clean and row-disabled logits on the same incoming states. Switch the three components independently for all eight combinations. The all-disabled endpoint equals CZ and the all-clean endpoint equals unedited recovery. M alone has a different CLS weight and is measured separately. No topology changes. Verify the endpoint identities numerically.

Primary locality comparison is the local versus distant within-set Shapley contribution on foreground mIoU and top-1. Compute each contribution by averaging its marginal effect across the six possible component orders. Shares are task-score points, can be negative and depend on this choice of components. Use paired image bootstraps including nonlinear recomputation of pooled IoUs. Also report probability-allocation effects. Repeat for radii 1 and 4. As a size control draw a fixed irregular set per query matching radius 2's count and keeping self. The larger set has more keys, and raw effect sizes need not equate to per-key importance. These edits isolate a routing computation, not absolute-position content. Report all outcomes including sign changes.
