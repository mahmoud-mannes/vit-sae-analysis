# P2: erasure ladder

RB-9 removes the per-slot mean at every site. For the four APE classifiers that is enough: the
held-out exact probe is at most 1.71% at any site, under the 2.04% criterion (4x chance). For the
four classifiers with RoPE the worst site stays between 2.35% and 2.95%, so the two groups were
compared with different amounts of position left. P2 makes the erasure stronger step by step and
reads the top-1 cost at the first step that meets the criterion.

The sites are the same as in RB-9 and each arm has its own sequential fit. RB-9 used one RPI
permutation per batch. P2 uses one per image, for the fits, SSDC and the probes, so its leftovers
are not directly comparable with the RB-9 numbers above.

| Arm | Edit at every site |
| --- | --- |
| `mean_a`, a = 0.25, 0.5, 0.75, 1 | subtract a times the positional component (per-slot mean minus the mean over slots) |
| `meansub_e`, e = 0.5, 0.9, 0.99, 0.999 | `mean_1`, then project out the top directions of the component that hold a share e of its energy |
| `offset_a` | control for `mean_a`: the same vectors at the wrong slots |
| `meanrand_e` | control for `meansub_e`: `mean_1`, then project out a random subspace of the same rank |
| `within_e` | control for `meansub_e`: project the same directions out of each token's deviation from its slot mean and keep the slot means |

## Reading

The rule was fixed before the first run and is saved in every result file. F is the cost of removing
position entirely. All costs are paired on the same 5,000 images.

For a `meansub_e` step there are two bounds:

- upper: its cost minus what the random subspace adds (`meanrand_e` minus `mean_1`)
- lower: its cost minus the cost of `within_e`

Position is barely used if the upper bound is under 10% of F. It is used if the lower bound is at
least 10% of F and more than 3 paired SE. Anything else is undecided. A `mean_a` step is read with
RB-9's rule: its cost against 10% of F, and more than 3 paired SE above `offset_a`.

## Running

```bash
P2_MODELS=deit3,naver python project_code/src/experiments/rope/p2_erasure/p2_pilot.py
```

These two are the pilot, since they share a training recipe. The other classifiers are `small`,
`reg1_gap`, `rope_ape`, `supervised`, `augreg` and `sam`.

- Same environment as the rebuttal runs: PyTorch 2.10.0+cu128, cuDNN 9.10.2, timm 1.0.29. The
  Hugging Face login needs access to `ILSVRC/imagenet-1k`.
- Output goes to `./p2_output` or `P2_OUT`. The same command picks up an interrupted run.
- Each model starts by repeating RB-9's intact and floor arms and stops if they are not identical.
  On another GPU the last digits can change. Set `RB9_STRICT=0` to go on anyway.
- RB-9's fit files are not in the repository. If you have them, point `P2_RB9_FITS` to the folder
  and RB-9's own fit and edit are repeated too.
- A fit goes through the model once and keeps the input of the current block for all 16,384 fitting
  images on the GPU. A ViT-B peaks at about 11.4 GB.

`p2_report.md` has one table per model with its reading, and `p2_ladder.csv` has the same numbers.
The raw results are in `p2_<model>.json` and `p2_perimage_<model>.npz`.
