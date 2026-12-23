"""Offline tests of axis order, phase restoration, and signed paired recovery."""
from pathlib import Path
import sys

import numpy as np
import pytest
import timm
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "project_code/src"))
from experiments.rope.p4_offsets import scale_report as report, scale_run as run


@pytest.fixture(scope="module")
def backbone():
    model = timm.create_model(run.MODELS["naver"], pretrained=False, dynamic_img_size=True)
    return run.backbones.Backbone("naver", model, "timm", "rope", (0.,)*3, (1.,)*3)


def test_native_xy_convention_and_grid_cleanup(backbone):
    rope = backbone.model.rope
    normal = rope.get_embed((28, 28)).reshape(28, 28, -1)
    run.check_phases(rope)
    for mode in ("row", "col", "both"):
        with run.scale(rope, mode):
            t = rope.get_embed((28, 28)).reshape(28, 28, -1)
            # A one-patch change in native space spans two patches on the scaled axis.
            for a in (0, 1):
                step = 2 if mode in ("both", ("row", "col")[a]) else 1
                torch.testing.assert_close(t[step*(1-a), step*a], normal[1-a, a])
        assert rope.ref_feat_shape is None
    with pytest.raises(RuntimeError):
        with run.intervention(backbone, "row", True)(backbone.model):
            assert [len(b._forward_pre_hooks) for b in backbone.blocks] == [1]*6 + [0]*6
            raise RuntimeError("simulated failure")
    assert not any(b._forward_pre_hooks for b in backbone.blocks)
    assert rope.ref_feat_shape is None


def synthetic():
    out = {}
    for k, (size, state, mode) in report.CONDITIONS.items():
        for h in (224, 448) if size == 448 else (224,):
            z = np.zeros((1000, 4, 2, 2))
            for a in range(2):
                t = 80 if size == 224 else 25
                if mode == "both":
                    t = 70
                elif mode == ("row", "col")[a]:
                    t = 65
                z[:, 2*a+1, :, a] = t * report.SHIFT / 100
            out[f"{k}_h{h}"] = z
    return out


def test_paired_rules_and_signed_ratios():
    z = synthetic()
    _, effects, gates = report.analyze(z, draws=20)
    assert gates["both_axes_majority"] and gates["both_axes_specific"]
    assert gates["intact_y"]["recovered_pct"] == pytest.approx(100*45/55)
    d = next(v for v in effects if v["contrast"] == "interaction")
    assert d["points"] == pytest.approx(5)
    z["s448_intact_col_h224"] = z["s448_intact_row_h224"]
    z["s448_intact_both_h224"][:, 3, :, 1] = -.01
    _, _, gates = report.analyze(z, draws=20)
    assert not gates["both_axes_specific"] and not gates["both_axes_majority"]
    assert gates["intact_x"]["recovered_pct"] < 0


def test_same_images_resampled_in_fraction():
    x = np.arange(1000, dtype=float)
    w = report.weights(30)
    scores = report.fraction(x+10, np.zeros_like(x), 1.2*(x+10), w)
    assert scores["low"] == pytest.approx(120)
    assert scores["high"] == pytest.approx(120)
    assert report.fraction(x, x, x, w) is None
    with pytest.raises(ValueError):
        report.movement(np.zeros((999, 4, 2, 2)), 0, 0)
