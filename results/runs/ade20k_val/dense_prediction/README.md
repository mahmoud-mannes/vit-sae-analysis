# ADE20K with frozen heads

Scene parsing with 150 classes: 20,210 training and 2,000 validation images, one linear head per model on patch tokens, trained on the unedited model and then frozen. Protocol and reading rules are in [the suite's README](../../../../project_code/src/dense_prediction/README.md). mIoU ± one standard error over images, losses paired by image.

**This task needs position, and Oxford Pets hides that.** Even a head trained without position reaches only 35 to 61% of the intact score.

## 224 px

| Model | Intact mIoU | Lost without position | Lost after recovery | mIoU of a head trained without position |
| --- | --- | --- | --- | --- |
| RoPE-B (naver) | 26.5 ± 0.5 | 20.5 ± 0.5 | 10.8 ± 0.4 | 14.3 ± 0.4 |
| RoPE-S (naver) | 20.9 ± 0.4 | 17.6 ± 0.4 | 12.3 ± 0.4 | 8.9 ± 0.3 |
| RoPE-B (reg1-gap) | 27.0 ± 0.5 | 22.4 ± 0.5 | 17.3 ± 0.5 | 10.9 ± 0.4 |
| RoPE-B (DINOv3) | 38.1 ± 0.6 | 28.8 ± 0.5 | 15.5 ± 0.5 | 20.6 ± 0.5 |
| RoPE+APE-B (naver) | 27.2 ± 0.5 | 22.3 ± 0.5 |  | 13.3 ± 0.4 |
| APE-B (supervised) | 30.4 ± 0.6 | 25.9 ± 0.6 |  | 10.6 ± 0.4 |
| APE-B (AugReg) | 25.1 ± 0.5 | 20.1 ± 0.5 |  | 10.7 ± 0.4 |
| APE-B (SAM) | 24.9 ± 0.5 | 20.3 ± 0.5 |  | 13.2 ± 0.4 |
| APE-B (DeiT-III) | 26.0 ± 0.5 | 22.8 ± 0.5 |  | 11.1 ± 0.3 |
| APE-B (DINO) | 25.9 ± 0.5 | 16.4 ± 0.4 |  | 15.8 ± 0.4 |

Recovery means rotations off in blocks 0–5 only. Heads trained and tested during recovery:

| Model | mIoU |
| --- | --- |
| RoPE-B (naver) | 22.3 ± 0.5 |
| RoPE-S (naver) | 13.7 ± 0.4 |
| RoPE-B (reg1-gap) | 16.8 ± 0.4 |
| RoPE-B (DINOv3) | 30.1 ± 0.6 |

- On Pets, naver ViT-B recovers to within 1.4 mIoU points. Here it gets back 59% of its intact score with the frozen head and 84% with a new one. For the four RoPE models the range is 36 to 59% and 62 to 84%.
- So part of the loss is the old head not reading the changed features, and part is really lost.
- RoPE and APE models do not separate on this task.

## 448 px

| Model | Intact mIoU | Lost without position | Lost after recovery | Intact mIoU, 224 head |
| --- | --- | --- | --- | --- |
| RoPE-B (naver) | 29.1 ± 0.5 | 23.9 ± 0.5 | 18.7 ± 0.4 | 23.5 ± 0.5 |
| RoPE-S (naver) | 21.8 ± 0.4 | 19.7 ± 0.4 | 16.9 ± 0.4 | 17.8 ± 0.4 |
| RoPE-B (reg1-gap) | 29.7 ± 0.5 | 26.7 ± 0.5 | 23.1 ± 0.5 | 25.5 ± 0.5 |
| RoPE-B (DINOv3) | 44.1 ± 0.6 | 41.2 ± 0.6 | 34.4 ± 0.6 | 38.7 ± 0.6 |
| RoPE+APE-B (naver) | 29.5 ± 0.5 | 25.7 ± 0.5 |  | 23.9 ± 0.5 |
| APE-B (supervised) | 34.6 ± 0.6 | 30.9 ± 0.6 |  | 32.5 ± 0.6 |
| APE-B (AugReg) | 28.4 ± 0.5 | 24.4 ± 0.5 |  | 25.5 ± 0.5 |
| APE-B (SAM) | 28.5 ± 0.6 | 23.3 ± 0.5 |  | 25.1 ± 0.5 |
| APE-B (DeiT-III) | 28.4 ± 0.5 | 26.5 ± 0.5 |  | 25.4 ± 0.5 |
| APE-B (DINO) | 28.3 ± 0.5 | 20.4 ± 0.5 |  | 26.4 ± 0.5 |

- The last column is the frozen 224 px head on the 28 x 28 grid. It keeps 88 to 94% of the score of a head trained at 448 px on the APE models, 81 to 88% on the RoPE models and 81% on the hybrid. The ranges meet, so this is a much weaker contrast than [placement](../../oxford_pets/dense_prediction/README.md).
- Recovery drops to 22 to 36% of the intact score.

## Files

`<model>.json`, `<model>_448.json` and `<model>_refit_from_6.json` have all metrics, paired losses, IoU per class and the environment. The heads are in `results/runs/oxford_pets/dense_prediction/heads` as `<model>_scenes.npz` and `<model>_scenes_448.npz`.

```bash
cd project_code/src
python -m dense_prediction.run_scenes --models naver --out OUT              # add --size 448 or --refit from_6
python -m dense_prediction.tables ../../results/runs/ade20k_val/dense_prediction
```
