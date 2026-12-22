"""Synthetic, download-free controls for the shared placement and late-read tests."""
import sys
from pathlib import Path

import numpy as np
import pytest
import timm
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "project_code/src"))
from experiments.rope.p4_offsets import late_read as lr, late_run, late_report
from experiments.rope.p4_offsets.attention import MODELS


def test_fit_and_rank_control():
    g = torch.Generator().manual_seed(33)
    x = torch.randn(8, 196, 16, generator=g)
    edit = lr.fit_edit(x, 4132)
    assert edit.random.shape == edit.basis.shape
    for mode in ("means", "project", "random"):
        y = edit.apply(x, mode)
        torch.testing.assert_close(y.mean(0), x.mean((0, 1)).expand_as(y[0]))
        if mode != "means":
            u = edit.basis if mode == "project" else edit.random
            assert ((y - edit.mean.mean(0)) @ u).abs().max() < 2e-6
    z = torch.eye(196).repeat(3, 1, 1)
    np.testing.assert_array_equal(late_run.ridge(z[:2], z[2:]), 100)


@torch.no_grad()
def test_late_cls_only_replays_and_preserves_pairs():
    torch.manual_seed(193)
    model = timm.create_model(MODELS["naver"], pretrained=False, dynamic_img_size=True).eval()
    # The untrained model initializes residual updates close to zero.
    # Give the synthetic attention path unit scale so edits reach the logits.
    for b in model.blocks[9:]:
        if b.gamma_1 is not None:
            b.gamma_1.fill_(1.)
            b.gamma_2.fill_(1.)
    x = torch.randn(2, 3, 224, 224)
    rope, states = lr.trajectories(model, x)
    assert set(states) == set(lr.SOURCES)
    z = states["patches"][0]
    torch.testing.assert_close(z[:, :1], states["none"][0][:, :1])
    torch.testing.assert_close(z[:, 1:], states["window"][0][:, 1:])
    inputs, ref = lr.trace(model, z, rope)
    saved = [t.clone() for t in inputs]
    perm = torch.randperm(196)
    edits = [lr.fit_edit(t, j) for j, t in enumerate(inputs)]
    logits = lr.replay(model, z, inputs, edits, rope, perm)
    assert set(logits) == set(lr.ARMS)
    for arm in ("identity", "permute_pairs"):
        torch.testing.assert_close(logits[arm], ref, atol=2e-5, rtol=1e-5)
    for arm in ("keys", "values", "no_phase", "joint"):
        assert not torch.allclose(logits[arm], ref), arm
    for x, y in zip(saved, inputs):
        torch.testing.assert_close(x, y, atol=0, rtol=0)
    pairs = {k: (a, b) for k, a, b in lr.pairs(model.blocks[9].attn, inputs[0], edits[0], rope, perm)}
    torch.testing.assert_close(pairs["keys"][1], pairs["identity"][1])
    assert not torch.allclose(pairs["keys"][0], pairs["identity"][0])
    assert not torch.allclose(pairs["values"][1], pairs["identity"][1])
    assert not torch.allclose(pairs["no_phase"][0], pairs["identity"][0])
    torch.testing.assert_close(pairs["values"][0], pairs["identity"][0])
    torch.testing.assert_close(pairs["no_phase"][1], pairs["identity"][1])
    torch.testing.assert_close(pairs["permute_pairs"][1], pairs["identity"][1][:, :, perm])
    torch.testing.assert_close(pairs["permute_phase"][1], pairs["identity"][1])


def test_both_axes_required(monkeypatch):
    pytest.importorskip("dense_prediction.suite", reason="requires the frozen suite in PR 12")
    from experiments.rope.p4_offsets import native_axes as axis

    def fake(task, o, heads):
        return {f"tracking_{r}_{a}": (o[i], 1.) for r in ("pooled", "prefix")
                for i, a in enumerate("yx")}

    def compare(task, a, b, heads):
        return fake(task, np.subtract(a, b), heads)

    monkeypatch.setattr(axis.suite, "summarise", fake)
    monkeypatch.setattr(axis.suite, "compare", compare)
    o = dict.fromkeys(axis.edits("naver", {}), (80., 75.))
    ref = {k: {"placement": fake(None, v, None)} for k, v in o.items()}
    o["row"] = (25., 71.)
    o["col"] = (78., 70.)
    assert not axis.report(o, None, ref)["primary"]
    o["col"] = (78., 62.)
    assert axis.report(o, None, ref)["primary"]
    o["sham"] = (70., 70.)
    with pytest.raises(ValueError):
        axis.report(o, None, ref)


def test_rescue_uses_edited_floor_and_same_images():
    assert late_report.ARMS == lr.ARMS and late_report.SOURCES == lr.SOURCES
    refs = dict(zip(lr.SOURCES, [np.arange(5000) < n for n in (4200, 3600, 1800, 3500)]))
    bits = {}
    for s, ref in refs.items():
        for k in (*lr.ARMS, "original"):
            bits[s + "_" + k] = ref
        for k in ("identity", "permute_pairs"):
            for field in ("_mismatch", "_maxerr"):
                bits[s + "_" + k + field] = np.zeros(5000)
    bits["patches_joint"] = np.arange(5000) < 3000
    bits["none_joint"] = np.arange(5000) < 1300
    rows, _ = late_report.score(bits, refs, draws=30)
    joint = rows[lr.ARMS.index("joint")]
    assert joint["retained"] == pytest.approx(100)
    assert joint["loss"] == pytest.approx(0)
    assert joint["patches_cost"] == pytest.approx(10)
    bits["patches_identity_mismatch"][1] = 1
    with pytest.raises(ValueError):
        late_report.score(bits, refs, draws=30)
