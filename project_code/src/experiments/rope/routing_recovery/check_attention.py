"""CPU identity checks. No model, GPU, data or network required."""

from types import SimpleNamespace

import torch
from timm.layers import apply_rot_embed_cat as rotate

from intervene import components


def check():
    gen = torch.Generator().manual_seed(38)
    a = SimpleNamespace(scale=64**-0.5)
    q, k, v = torch.randn(3, 2, 3, 17, 64, generator=gen).unbind()
    u = torch.arange(16)
    angle = torch.stack((u // 4, u % 4), dim=1).repeat_interleave(32, dim=1) * 0.2

    def phase(theta):
        return torch.cat((theta.sin(), theta.cos()), dim=-1)

    def reference(theta):
        queries = rotate(q[:, :, 1:], phase(theta)) * a.scale
        keys = torch.cat((k[:, :, :1], rotate(k[:, :, 1:], phase(theta))), dim=2)
        probability = (queries @ keys.transpose(-1, -2)).softmax(-1)
        alpha = probability[..., :1]
        mixture = (probability[..., 1:] @ v[:, :, 1:]) / (1 - alpha)
        return probability @ v, alpha, mixture

    clean, alpha, mix = reference(angle)
    for axis, start in [("row", 0), ("col", 32)]:
        disabled = angle.clone()
        disabled[:, start : start + 32] = 0
        off, off_alpha, off_mix = reference(disabled)
        assert not torch.allclose(clean, off)
        expected = {
            "keep_none": off,
            "keep_czm": clean,
            "keep_cz": alpha * v[:, :, :1] + (1 - alpha) * off_mix,
            "keep_m": off_alpha * v[:, :, :1] + (1 - off_alpha) * mix,
            "shift": clean,
        }
        for mode, target in expected.items():
            actual, _ = components(a, q, k, v, phase(angle), axis, 0, mode, None)
            torch.testing.assert_close(actual, target, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    check()
