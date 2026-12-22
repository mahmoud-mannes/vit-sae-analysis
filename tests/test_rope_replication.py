"""Offline tests for translation, donor direction and CLS patch substitutions."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "project_code/src"))
from experiments.rope.p4_offsets.border import replicate as r


def test_rectangle_and_true_movement():
    masks = torch.full((2, 224, 224), 2)
    masks[0, 22:34, 44:68] = 1
    masks[0, 0, 0] = 3
    y, valid = r.centers(masks)
    assert valid.tolist() == [True, False]
    torch.testing.assert_close(y[0], torch.tensor([28 / 224, 56 / 224]))
    true = r.translated(y[:1], torch.tensor([[6, 7], [8, 7]]) / 14)
    torch.testing.assert_close(true[1] - true[0], torch.tensor([2 / 14, 0]))


def test_crossed_prefix_and_patches():
    z = torch.arange(4 * 197).reshape(4, 197, 1)
    bad = -z - 1
    out = r.crossed(z, bad, "opposite")
    assert torch.equal(out[:, :1], bad[:, :1])
    assert torch.equal(out[:, 1:], z[[1, 0, 3, 2], 1:])
    assert torch.equal(r.crossed(z, bad, "prefix")[:, :1], z[:, :1])
    assert torch.equal(r.crossed(z, bad, "patches")[:, 1:], z[:, 1:])
    with pytest.raises(ValueError):
        r.crossed(z, bad, "invalid")


def test_prefix_update_changes_only_cls_and_restores_original():
    import timm

    torch.manual_seed(913)
    model = timm.create_model(r.MODELS["naver"], pretrained=False, dynamic_img_size=True).eval()
    c = r.core.Controller(model, "naver", {i: torch.zeros(2, 12, 27) for i in range(12)}, "tables")
    with torch.no_grad(), c.active():
        z = torch.randn(2, 197, 768)
        donor = torch.randn_like(z)
        block = model.blocks[9]
        rope = torch.ones(196, 128)
        original = block(z, rope=rope)
        torch.testing.assert_close(r.prefix_update(block, z, donor, "self", rope), original)
        for term in ("k", "v", "kv"):
            result = r.prefix_update(block, z, donor, term, rope)
            torch.testing.assert_close(result[:, 1:], original[:, 1:])
            assert not torch.allclose(result[:, 0], original[:, 0])
        reference = block(r.crossed(donor, z, "patches"), rope=rope)
        torch.testing.assert_close(result[:, :1], reference[:, :1])
        torch.testing.assert_close(block(z, rope=rope), original)
