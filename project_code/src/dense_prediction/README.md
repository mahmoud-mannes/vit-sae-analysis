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
| `box_centre` | pooled patches, or the first prefix token | where is the centre of the pet, in y and x | `error`, `gain` over always guessing the training median |
| `placement` | same | the same pet at four places on a plain canvas: how far, and which way, did it move | `tracking`, `direction`, `side` |

A per-patch head knows each token's slot, so segmentation mostly tests content. The other two heads see one
vector per image with no slot information, so position has to come from the features. y is the row axis and x
the column axis, which makes both of them axis-specific. The prefix token is CLS, except on reg1-gap, where it
is the register. `suite.per_image` defines every metric.

Models: the ten of the RB runs (`backbones.MODELS`), in float32, at 224 px unless you pass a `size`. Named conditions: `off` (no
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

Added later on 22 December, after the frozen results of the RoPE models at 224 px were in, so read it as a
follow-up: `--refit from_6` trains and tests the heads on the recovering model. It asks whether that model holds
position in some linear form that the frozen head misses.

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

## Larger inputs, fixed on 22 December 2026 before the first run at 320 or 448 px

`pets.load(size=448)` and `do_dense_prediction(..., size=448)` run the same tasks on a 28 x 28 grid (320 px: 20 x 20).

- **Same targets.** Splits, box centres and the list of usable images come from the 224 px arrays.
- **Placement.** At 448 px the scene is the 224 px one at twice the resolution: a pet of 16 patches that moves
  by 8. The 20 x 20 grid cannot hold it exactly, so 320 px uses a pet of 12 patches that moves by 6. `tracking`
  is a share of the true move, so it can be compared between sizes.
- **Two heads on the same features.** The *224 heads* are the frozen ones, carried over unchanged. They ask the
  extrapolation question: does what was learned at 224 px still work on a larger grid? The *own* heads are
  trained on the intact model at the new size. They ask what the features contain there.
- **Position code.** Learned embeddings are interpolated to the new grid. In the three naver models (`naver`,
  `small`, `rope_ape`) the rotations count in patches, so a larger grid holds offsets they never saw. `reg1_gap`
  and `DINOv3` rescale their coordinates to the image, so their offsets stay in the range they know. Read these
  two groups separately.

Checks: 2 and 3 above at every size, and the per-batch SSDC at 320 px within 0.001 of RB-7a.

How to read it: a drop with the 224 heads but not with the own heads means the features still hold the
information in a form the old head cannot read. A drop with both means the features lost it. Losses under
`off` and `from_6` are compared between sizes within one model, on the same test images.

## Scene parsing on ADE20K, fixed on 22 December 2026 before its first run

`scenes.do_scene_parsing(model, intervention)` scores 150 classes on the 2,000 validation images. It takes the
same interventions as the Pets tasks.

- **Head.** One linear layer on the patch tokens at the same tap, trained on all 20,210 training images with
  the class shares of each patch as targets (AdamW, 10 epochs, fixed seed), then frozen. Pixels labelled
  "other" are never trained on or scored.
- **Score.** Mean IoU over the 150 classes and pixel accuracy, on labels squashed to 448 x 448 at every input size.
  Published linear probes use crops or sliding windows at 512 px, so ours will sit below them.
- **Refit.** A head trained and tested without position, at 224 px only. It shows what content alone can do.
- **Refit under recovery.** Added after the frozen 224 px results were in: `--refit from_6` trains and tests a
  head on the recovering model. It asks whether what recovery misses is lost or only unreadable for the old head.
- **Larger inputs.** The rules above hold here too: the 224 head carried over, next to one trained at that size.

How to read it: the intact-minus-edit difference in mean IoU, with its paired error, is the main number. The
per-class table is for describing where a loss sits. Before any claim about classes, rank them by how well
their position alone predicts them in the training labels, and test the ranking against the loss.

## Rotation scaling inside one model, fixed on 23 December 2026 before its first run

At 448 px the 224 heads fail on `naver` and `small`. Across models, scaling and encoding change together, so
here only the scaling changes: same weights, images and patches, another reference grid for the rotations.

- **Arms.** `native`, `both` axes rescaled, `rows` only, `columns` only, and `both` during recovery. The naver
  models get coordinates 0 to 13.5 in place of 0 to 27, so one patch is half a step. `reg1_gap` already
  stretches with the image, so it gets the opposite: the patch steps it has at 224 px, a (32, 32) reference.
- **Three heads on the same features.** The 224 heads, the 448 heads, and new heads trained on the rescaled
  model. The new ones ask whether the rescaled model still holds the position at all.
- **Top-1.** 5,000 ImageNet validation images, upsampled from 256 px, native against rescaled. It shows whether
  the half steps hurt the model itself.

Reading rule for `naver` and `small`, agreed with Jiwon, on `placement` with the pooled head:

1. The 224 head on the rescaled model regains at least two thirds of its 224 px tracking on both axes: scaling
   explains the drop.
2. It does not, but the new head does: scaling is not the whole reason.
3. The new head misses the line too: open, because the half steps may just be hurting the model.

`reg1_gap` is read on its own and gets no verdict. Any claim stays with the naver models. The CLS and register
heads are reported next to the pooled ones. A [run on `naver`](https://github.com/mahmoud-mannes/vit-sae-analysis/pull/16)
by raxec came first, so its results with the two old heads were known when this was written. The new heads, `small` and
`reg1_gap` were not.

Checks: the rescaled table equals the 224 px one where the positions coincide (to 1e-5), native tracking within
0.1 points of our earlier runs and `naver` within 0.1 of raxec's, no predicted move without rotations, and the
same features bit for bit after all arms.

## Rebuilding heads on dense tasks, fixed on 27 December 2026 before the run

RB-0, RB-3 and RB-7 showed that the heads that rebuild position matter for top-1 after early RoPE is removed.
This repeats that test on our dense tasks, for `naver`, `small` and `reg1_gap` at 224 px (91UE Q4).

- **Arms, the same as in the RB runs.** The window is no rotations in blocks 0-5. On top of it, rotations off in
  one head, for every head in blocks 6-10; in the six top SSDC heads; or in one of RB-7's 48 random sets, which
  have the same number of heads in each block. That is 110 arms on the ViT-B models and 80 on ViT-S. RB-0 also
  tested block 11, but our heads read the input of that block, so its own heads cannot change a score here.
- **Measures.** Pets mIoU and ADE20K mIoU with the frozen heads, which play the part of the frozen classifier in
  top-1. Row and column tracking on `placement` with the pooled heads trained under recovery, because the frozen
  ones hardly follow a column move there. A cost is the window's score minus the arm's, paired by image.
- **Also reported, without a verdict:** tracking with the frozen heads and with the prefix token, Pets mIoU with
  the recovery heads, and the distance from a perfect move, because tracking can drift past 100%.

Reading rules, taken from RB-7 where it had one:

1. *Six heads.* Holds if they cost more than all 48 random sets, holds at 95% if more than at least 46, and does
   not hold otherwise.
2. *Single heads.* A head's SSDC cost (RB-0) tracks its cost here if Spearman's rho is positive over all heads and
   within blocks, with p < 0.05 when costs are shuffled inside each block. The same numbers for its top-1 cost are
   reported next to it.
3. *Named head.* (6,6), (7,4) and (6,9) from Section 4.5 keep their rank if they are among the three costliest.
4. *Axis.* A head that RB-2 calls a row or a column head keeps its axis if it costs a larger share of the tracking
   on that axis than on the other, by more than two standard errors.
5. *Per model.* The top-1 result carries over if rule 1 holds, at either level, on every usable measure. It partly
   carries over if it holds on some of them.

A measure is usable if the window has something to lose: mIoU more than three standard errors above no position,
or tracking of at least 25%. By our earlier runs that leaves out the columns on `small` (10.7%), and with them its
axis reading.

Known before the run: the window's own scores, and raxec's P4 work, which ranked single heads in blocks 6-8 by
Pets mIoU on training images and edited groups of them on `naver` and `small`. The ADE20K and `placement` costs of
these arms are new, and on `reg1_gap` so are the Pets ones.

Checks: the window repeats our earlier scores within 0.1 points, the shortcut that runs blocks 0-5 once for all
arms gives the same features as the full forward pass, turning off all heads of block 6 one by one equals
turning the block off, no predicted move without rotations, and the same features bit for bit afterwards. The
tests also feed RB-7's top-1 costs to this analysis and get RB-7's published reading back.

The [results](../../../results/runs/oxford_pets/rebuilding_heads/README.md) are next to the other Oxford Pets runs.

## Reproduce

```bash
cd project_code/src
export DENSE_DATA=/some/scratch/pets      # arrays, about 1.4 GB, plus the 810 MB download
python -m dense_prediction.run_baselines --out OUT
python -m dense_prediction.run_baselines --out OUT --size 448      # 5.5 GB of arrays more; needs the 224 heads
python -m dense_prediction.run_scaling --models naver small reg1_gap --out OUT          # --top1 for ImageNet
python -m dense_prediction.run_heads --models naver small reg1_gap --out OUT            # also needs ADE20K
```

The heads everyone scores with live in `results/runs/oxford_pets/dense_prediction/heads`, next to the
[results](../../../results/runs/oxford_pets/dense_prediction/README.md).
