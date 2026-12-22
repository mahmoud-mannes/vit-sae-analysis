# Dense prediction with frozen heads

Scores an intervention on spatial tasks. Each head is linear, trained once on the unedited model and then
frozen, so a drop means the existing head lost something it was using.

```python
from dense_prediction import compare, do_dense_prediction, load_backbone, load_heads

naver = load_backbone("naver")
intact = do_dense_prediction(naver, "placement")
off = do_dense_prediction(naver, "placement", "off")
off["metrics"]["tracking_pooled_y"]                  # (value, standard error)
compare("placement", intact["output"], off["output"], load_heads("naver"))   # paired differences
```

Your own edit goes in as a function that takes the raw model and returns a context manager:

```python
from experiments.rope.p4_offsets.attention import intervention
do_dense_prediction(naver, "placement", lambda m: intervention(m, "naver", "both", tables))
```

The suite runs the model's normal forward pass, so hooks and patched forwards work as they are. It raises an
error if an edit leaves a hook, a patched forward or a changed weight behind.

## Tasks

| Task | Head reads | Question | Main numbers |
|---|---|---|---|
| `segmentation` | each patch token | pet or background, per pixel | `miou` |
| `box_centre` | pooled patches, or the first prefix token | where is the centre of the pet, in y and x | `error`, `gain` over a constant guess |
| `placement` | same | the same pet at four places on a plain canvas: how far, and which way, did it move | `tracking`, `direction`, `side` |

A per-patch head knows each token's slot, so segmentation mostly tests content. The other two heads see one
vector per image with no slot information, so position has to come from the features. y is the row axis and x
the column axis, which makes both of them axis-specific. The prefix token is CLS, except on reg1-gap, where it
is the register. `suite.per_image` defines every metric.

Models: the ten of the RB runs (`backbones.MODELS`), at 224 px in float32. Named conditions: `off` (no
rotations, zeroed embedding, or both on the hybrid), `rope_off`, `ape_off`, and `from_6` (rotations off in blocks 0-5).

## Protocol, fixed on 22 December 2026 before the first run

- **Data.** Oxford-IIIT Pet, squashed to 224 x 224, with the splits of the P4 runs: 1,536 training images, 192
  for the penalty, all 3,669 test images. `placement` uses the first 1,000 test images. Images without a
  foreground pixel at this size are left out of the two coordinate tasks.
- **Features.** The normalised input to the last block's attention, where our probes and block 11 SSDC read.
- **Heads.** Segmentation repeats P4's weighted ridge. The coordinate heads are ridge regressions with the
  penalty chosen on the 192 images. Placement trains on four random positions per image, out of 49.
- **Placement.** The pet image, shrunk to 8 x 8 patches, sits on a mean-colour canvas. The test pairs move it by
  exactly four patches along one axis, so both images of a pair contain the same patches.
- **Refit.** Only a side check, and only for the coordinate tasks: heads trained and tested without position.
  It separates "position is gone" from "the frozen head cannot find it".

Checks:

1. mIoU on naver ViT-B and ViT-S within 0.1 of the P4 runs, for intact, off and from_6.
2. Without position, no predicted move above 1% of the shift, with the frozen and with the refitted head.
3. The backbone gives the same features, bit for bit, after all conditions.

How to read a result:

- A coordinate readout counts as usable only if the intact model passes: `gain` more than 3 standard errors above
  zero for `box_centre`, `tracking` of at least 25% and more than 3 standard errors for `placement`. We report
  readouts that fail, but do not interpret their losses.
- Compare conditions with the paired errors from `compare`.
- `error` on a frozen head also rises when an edit shifts all predictions by the same amount. `tracking` does
  not, so it is the main number for position.

## Reproduce

```bash
cd project_code/src
export DENSE_DATA=/some/scratch/pets      # arrays, about 1.4 GB, plus the 810 MB download
python -m dense_prediction.run_baselines --out OUT
```

The heads everyone scores with live in `results/runs/oxford_pets/dense_prediction/heads`, next to the
[results](../../../results/runs/oxford_pets/dense_prediction/README.md).
