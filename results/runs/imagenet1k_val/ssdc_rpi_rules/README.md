# SSDC with one shuffle per batch and with one per image

RPI has used one permutation for a whole batch, so 1,000 images at batch size 256 share 4 permutations. `per_image=True` draws a new one for every image. This folder has both, on the same 1,000 images and the same four seeds, for all ten models.

**The shuffle rule changes the numbers a lot.** Block 11 SSDC of the intact model rises on all ten, for example from 0.438 to 0.712 on naver ViT-B. Recovery on the four RoPE models goes from 50–70% of the intact value to 84–98%.

| Model | Intact, per batch | Intact, per image | No position, per batch | No position, per image | Recovery, per batch | Recovery, per image |
| --- | --- | --- | --- | --- | --- | --- |
| RoPE-B (naver) | 0.438 (0.429 to 0.455) | 0.712 (0.704 to 0.718) | -0.003 (-0.025 to 0.022) | 0.008 (-0.011 to 0.024) | 0.306 (0.285 to 0.330) | 0.697 (0.693 to 0.706) |
| RoPE-S (naver) | 0.375 (0.343 to 0.409) | 0.619 (0.609 to 0.639) | -0.001 (-0.014 to 0.015) | 0.004 (-0.001 to 0.007) | 0.235 (0.222 to 0.244) | 0.563 (0.556 to 0.572) |
| RoPE-B (reg1-gap) | 0.426 (0.419 to 0.440) | 0.647 (0.634 to 0.655) | -0.001 (-0.006 to 0.013) | 0.002 (-0.023 to 0.043) | 0.223 (0.207 to 0.245) | 0.603 (0.587 to 0.613) |
| RoPE-B (DINOv3) | 0.851 (0.848 to 0.855) | 0.964 (0.963 to 0.965) | -0.006 (-0.033 to 0.025) | 0.001 (-0.013 to 0.009) | 0.427 (0.410 to 0.443) | 0.808 (0.802 to 0.813) |
| RoPE+APE-B (naver) | 0.409 (0.394 to 0.426) | 0.677 (0.669 to 0.686) | -0.004 (-0.019 to 0.015) | 0.006 (-0.021 to 0.034) |  |  |
| APE-B (supervised) | 0.192 (0.176 to 0.203) | 0.245 (0.225 to 0.263) | -0.003 (-0.017 to 0.007) | -0.005 (-0.016 to 0.008) |  |  |
| APE-B (AugReg) | 0.379 (0.371 to 0.387) | 0.419 (0.416 to 0.421) | 0.001 (-0.003 to 0.004) | -0.001 (-0.017 to 0.010) |  |  |
| APE-B (SAM) | 0.476 (0.470 to 0.487) | 0.616 (0.613 to 0.620) | -0.007 (-0.028 to 0.015) | 0.005 (-0.007 to 0.022) |  |  |
| APE-B (DeiT-III) | 0.396 (0.384 to 0.420) | 0.592 (0.587 to 0.599) | -0.007 (-0.027 to 0.018) | -0.007 (-0.015 to -0.002) |  |  |
| APE-B (DINO) | 0.500 (0.476 to 0.524) | 0.731 (0.726 to 0.738) | -0.008 (-0.037 to 0.022) | 0.003 (-0.021 to 0.031) |  |  |

Means over the four seeds, with the lowest and highest seed in brackets. Recovery means rotations off in blocks 0–5 only.

- With a shared permutation, neighbouring image patches land on the same wrong places in all 256 images, and averaging over the batch cannot remove that pattern. With one permutation per image it averages out.
- `per_image` is off by default, so existing scripts give the same numbers as before. The per-batch values here match the published ones.

Check: all 64 published values (per-batch for every model, and both rules on naver ViT-B and ViT-S) are reproduced within 0.001. The largest gap is 0.0004.

`<model>.json` has the curves for all 12 blocks, by condition, rule and seed.

```bash
cd project_code/src
python experiments/ssdc_rpi_rules.py --models naver deit3 --out OUT
```
