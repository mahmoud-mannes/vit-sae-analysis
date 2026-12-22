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


def test_movement_is_signed_and_paired():
    from experiments.rope.p4_offsets.border import replica_report as replay

    pred = np.zeros((768, 2, 4, 2))
    pred[:, 1, 0, 0] = 2 / 14
    np.testing.assert_allclose(replay.delta(pred, 0), 100)
    np.testing.assert_allclose(replay.delta(pred[:, ::-1], 0), -100)
    x = dict(tables=np.array([1., -1, 1, 1]), row=np.array([-1., -1, 1, -1]),
             col=np.array([1., 1, 1, 0]))
    assert replay.signs(x) == dict(n=4, initially_positive=3, reversed_row=2,
                                   reversed_col=0, reversed_row_only=1)


def test_control_and_wrong_axis_differences():
    from experiments.rope.p4_offsets.border import replica_report as replay

    x = {"native": 30, "global": 10, "middle_row_inner": 26,
         "middle_row_outer": 24, "middle_col_inner": 28, "middle_col_outer": 27}
    for kind in ("copy", "matched"):
        for arm, score in (("outer", 9), ("inner", 6), ("opposite", 3)):
            x[f"middle_{kind}_{arm}"] = score
    effects = replay.control_contrasts(x, "middle")
    assert effects["extra_cost"] == 2
    assert effects["specificity"] == 1
    assert effects["over_control"] == 3
    assert effects["over_opposite"] == 6
    assert effects["copy_gain"] == -1


def test_split_duplicate_protection():
    from experiments.rope.p4_offsets.border import replica_report as replay

    seq = iter(range(4032))
    parts = {k: [next(seq) for _ in range(192 if k == "dev" else 768)]
             for k in ("test", "train", "dev", "pilot", "original")}
    hashes = {k: k for k in range(4032)}
    info = dict(parts=parts, decoded_sha256=hashes)
    replay.audit_split(info)
    hashes[4031] = hashes[0]
    with pytest.raises(ValueError):
        replay.audit_split(info)
    hashes[4031] = 4031
    parts["test"][0] = parts["pilot"][0]
    with pytest.raises(ValueError):
        replay.audit_split(info)
