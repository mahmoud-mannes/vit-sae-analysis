"""Synthetic CPU checks for the P4 design. No network or pretrained weights."""

import sys
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pytest
import timm
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "project_code/src"))
from experiments.rope.p4_offsets import attention as att
from experiments.rope.p4_offsets import environment, protocol, run
from experiments.rope.p4_offsets.shuffle import shuffle_patches, ssdc11


@pytest.mark.parametrize("name", list(att.MODELS))
@torch.no_grad()
def test_architecture_and_cleanup(name):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(23)
        model = timm.create_model(
            att.MODELS[name], pretrained=False, dynamic_img_size=True
        ).eval()
        x = torch.randn(1, 3, 224, 224)
        a = model.blocks[6].attn
        if name == "reg1_gap":
            assert model.cls_token is None and model.global_pool == "avg"
            # Fresh Eva models initialize these to zero. Exercise the pretrained path.
            a.q_bias.normal_(std=0.2)
            a.v_bias.normal_(std=0.2)
        z, r = model._pos_embed(model.patch_embed(x))
        u = model.blocks[6].norm1(z)
        reference = a(u, rope=r)
        q, k, v = att.qkv(a, u)
        rq, rk = att._rotate(q, r), att._rotate(k, r)
        actual = torch.nn.functional.scaled_dot_product_attention(rq, rk, v)
        projected = a.proj(a.norm(actual.transpose(1, 2).reshape_as(u)))
        torch.testing.assert_close(projected, reference, atol=3e-6, rtol=1e-5)

        tables = att.fit_tables(model, name, [x], expected=1)
        assert set(tables) == {6, 7, 8}
        assert tables[6].shape == (2, a.num_heads, 27)
        bias = att.lookup(tables[6], "both")
        torch.testing.assert_close(
            bias, att.lookup(tables[6], "row") + att.lookup(tables[6], "col")
        )
        result = att.combine(q, k, v, r, bias[1:2], [1])
        torch.testing.assert_close(result[:, :, 0], actual[:, :, 0], atol=0, rtol=0)
        torch.testing.assert_close(result[:, [0, 2]], actual[:, [0, 2]], atol=0, rtol=0)
        # Direct reference from a full attention matrix, keeping its first column.
        prob = ((rq[:, 1, 1:] / 8) @ rk[:, 1].transpose(1, 2)).softmax(-1)
        mix = ((q[:, 1, 1:] / 8) @ k[:, 1, 1:].transpose(1, 2) + bias[1]).softmax(-1)
        full = torch.cat(
            [prob[:, :, :1], mix * prob[:, :, 1:].sum(-1, keepdim=True)], -1
        )
        torch.testing.assert_close(
            result[:, 1, 1:], full @ v[:, 1], atol=2e-6, rtol=1e-5
        )

        for arm, first in (("late_none", 6), ("late_both", 6), ("intact_both", 0)):
            expanded = {i: tables[6] for i in range(first, 12)}
            with att.intervention(model, name, arm, expanded):
                assert [
                    i for i, b in enumerate(model.blocks) if "forward" in vars(b.attn)
                ] == list(range(first, 12))
                assert [
                    i for i, b in enumerate(model.blocks) if b._forward_pre_hooks
                ] == list(range(first))
                assert model(x).shape == (1, 1000)
        with att.intervention(model, name, "both", tables, [(6, 1)]):
            assert "forward" in vars(a) and "forward" not in vars(model.blocks[7].attn)
            assert model(x).shape == (1, 1000)
            with pytest.raises(RuntimeError), att.intervention(model, name, "window"):
                pass
        # All three selected blocks run on the ordinary model path.
        for arm in att.EDITS:
            with att.intervention(model, name, arm, tables):
                assert [
                    i for i, b in enumerate(model.blocks) if "forward" in vars(b.attn)
                ] == [6, 7, 8]
                assert model(x).isfinite().all()
        with pytest.raises(ValueError), att.intervention(model, name, "col", tables):
            model(x[:, :, :192, :192])
        for arm, stop in (("baseline", 0), ("floor", 12), ("window", 6), ("none", 6)):
            with att.intervention(model, name, arm):
                assert [bool(b._forward_pre_hooks) for b in model.blocks] == [
                    i < stop for i in range(12)
                ]
        assert not hasattr(model, "_p4_active")
        assert all(
            not b._forward_pre_hooks and "forward" not in vars(b.attn)
            for b in model.blocks
        )
        torch.testing.assert_close(a(u, rope=r), reference, atol=0, rtol=0)


def test_signed_offset_controls():
    table = torch.stack([torch.arange(-13, 14), 100 * torch.arange(-13, 14)])[:, None]
    row, col = (att.lookup(table, arm)[0] for arm in ("row", "col"))
    assert row[14, 1] == 1 and col[14, 1] == -100
    assert row[0, 195] == -13 and col[0, 195] == -1300
    shuffled = att.lookup(table, "scrambled")[0]
    asymmetric = table.float().square() + table
    both = att.lookup(asymmetric, "both")
    torch.testing.assert_close(
        att.lookup(asymmetric, "flipped"), both.transpose(-2, -1)
    )
    torch.testing.assert_close(
        att.lookup(asymmetric, "symmetric"), (both + both.transpose(-2, -1)) / 2
    )
    assert not torch.equal(shuffled, row + col)
    assert torch.equal(shuffled, -shuffled.T)
    assert sorted(shuffled[::14, 0].tolist()) == list(range(14))
    assert torch.equal(shuffled, att.lookup(table, "scrambled")[0])


def test_shuffle_replay_and_batch_invariance():
    model = nn.Module()
    model.patch_embed = nn.Module()
    model.patch_embed.proj = nn.Identity()
    proj = model.patch_embed.proj
    x = torch.arange(196).view(1, 1, 14, 14).expand(5, 2, 14, 14)
    state = torch.get_rng_state()
    with shuffle_patches(model, "batch", 77):
        y = proj(x)
    g = torch.Generator().manual_seed(77)
    torch.empty((), dtype=torch.int64).random_(generator=g)
    idx = torch.randperm(196, generator=g)
    assert torch.equal(y.flatten(2), x.flatten(2)[:, :, idx])
    with shuffle_patches(model, "image", 77):
        all_at_once = proj(x)
    with shuffle_patches(model, "image", 77):
        split = torch.cat([proj(x[:2]), proj(x[2:])])
    assert torch.equal(split, all_at_once)
    assert torch.equal(split[0], y[0])
    assert not torch.equal(split[0], split[1])
    assert torch.equal(split.flatten(2).sort(-1).values, x.flatten(2))
    assert torch.equal(torch.get_rng_state(), state)
    assert not proj._forward_hooks


def test_no_held_out_labels_in_selection():
    rng = np.random.default_rng(7)
    fold = protocol.split_folds(100)
    base = np.ones(100, dtype=np.int8)
    singles = {
        (i, h): rng.integers(0, 2, 100, dtype=np.int8)
        for i in att.BLOCKS
        for h in range(6)
    }
    for held in (0, 1):
        groups = protocol.groups(base, singles, fold, held)
        altered = {k: np.where(fold == held, 1 - v, v) for k, v in singles.items()}
        assert groups == protocol.groups(base, altered, fold, held)
        target = Counter(i for i, h in groups["ranked"])
        for heads in groups.values():
            assert len(set(heads)) == len(heads) == 6
            assert Counter(i for i, h in heads) == target
    np.testing.assert_array_equal(
        protocol.join_folds(fold, [fold[fold == i] for i in (0, 1)]), fold
    )


def test_ssdc_uses_block_input_and_cleans_up():
    class Toy(nn.Module):
        def __init__(self):
            super().__init__()
            self.patch_embed = nn.Module()
            self.patch_embed.proj = nn.Identity()
            self.num_prefix_tokens = 1
            self.blocks = nn.ModuleList([nn.Module() for _ in range(12)])
            self.blocks[11].attn = nn.Identity()

        def forward(self, x):
            z = self.patch_embed.proj(x).flatten(2).transpose(1, 2)
            return self.blocks[11].attn(torch.cat((z[:, :1], z), 1))

    model = Toy()
    grid = torch.arange(196)
    x = (
        torch.stack([grid % 14, grid // 14, torch.ones_like(grid)])
        .float()
        .reshape(1, 3, 14, 14)
    )
    batches = [x.expand(n, 3, 14, 14) for n in (256, 256, 256, 232)]
    first = ssdc11(model, batches)
    assert np.isfinite(first) and first == ssdc11(model, batches, "image")
    assert first != ssdc11(model, batches, "batch")
    assert not model.blocks[11].attn._forward_pre_hooks
    assert not model.patch_embed.proj._forward_hooks


def test_driver_resume_and_anchors(tmp_path, monkeypatch):
    """Exercise every condition and the fold reassembly on a toy classifier."""
    model = nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.eye(2))
    x = torch.eye(2).repeat(10, 1)
    y = torch.arange(20) % 3
    batches = [(x[:7], y[:7]), (x[7:], y[7:])]
    truth = (x.argmax(1) == y).numpy().astype(np.int8)
    anchors = {k: truth for k in att.BASELINES}
    refs = {k: {"ssdc": [0.1] * 12} for k in ("baseline", "floor", "Cref")}
    singles = {(b, h): truth.copy() for b in att.BLOCKS for h in range(6)}
    monkeypatch.setattr(run, "intervention", lambda *a: nullcontext())
    monkeypatch.setattr(run, "ssdc11", lambda *a: 0.1)
    monkeypatch.setattr(
        run,
        "fit_tables",
        lambda *a, blocks, intact: {b: torch.zeros(2, 6, 27) for b in blocks},
    )
    args = (model, "small", batches, batches, anchors, singles, refs, tmp_path, [])
    run.lock_run(tmp_path, {"revision": 1})
    summary = run.evaluate(*args)
    assert len(summary["top1_pct"]) == 31
    assert all(abs(v - truth.mean() * 100) < 1e-7 for v in summary["top1_pct"].values())
    assert all(v["estimate"] == 0 for v in summary["paired_points"].values())
    monkeypatch.setattr(
        run, "classify", lambda *a: pytest.fail("should use saved counts")
    )
    assert summary == run.evaluate(*args)
    with pytest.raises(RuntimeError):
        run.lock_run(tmp_path, {"revision": 2})
    anchors["baseline"] = 1 - truth
    with pytest.raises(AssertionError):
        run.evaluate(*args)
    anchors["baseline"] = truth
    refs["Cref"]["ssdc"][11] = 0.3
    with pytest.raises(AssertionError):
        run.evaluate(*args)


def test_environment_stops_before_loading(monkeypatch):
    monkeypatch.setattr(
        environment, "inspect", lambda: {"mismatches": {"cudnn": 92600}}
    )
    monkeypatch.setattr(
        run, "load_rope", lambda **kwargs: pytest.fail("must stop before loading")
    )
    with pytest.raises(RuntimeError, match="cudnn"):
        run.run("naver", None, None, None)


def test_effect_scales_and_overshoot():
    yes = np.ones(10, dtype=np.int8)
    no = np.zeros_like(yes)
    scores = {k: yes for k in (*att.BASELINES, *att.EDITS, *att.EXTENDED)}
    scores.update(
        floor=np.array([1] * 5 + [0] * 5), none=no, both=np.array([1] * 9 + [0])
    )
    for g in ["ranked"] + [f"random{i}" for i in range(protocol.DRAWS)]:
        scores[g + "_none"] = scores["floor"]
        scores[g + "_both"] = yes
    summary = protocol.summarize(scores, draws=100)
    assert summary["descriptive_ratios"]["both_over_choice_loss"] == pytest.approx(0.9)
    assert summary["descriptive_ratios"]["choice_loss_over_total"] == 2
    assert summary["paired_points"]["full_choice_loss"]["estimate"] == 100
    assert summary["matched_random_losses_pp"] == [50] * 8
    scores["floor"] = yes
    assert (
        protocol.summarize(scores, draws=100)["descriptive_ratios"][
            "choice_loss_over_total"
        ]
        is None
    )


def test_paper_decision_thresholds():
    def hits(k):
        return (np.arange(5000) < k).astype(np.int8)

    scores = {
        "window": hits(4000),
        "none": hits(1000),
        "scrambled": hits(2000),
        "flipped": hits(2500),
        "symmetric": hits(2999),
    }
    for k, expected in [
        (1999, "no"),
        (2000, "partial"),
        (2999, "partial"),
        (3000, "passes"),
    ]:
        scores["both"] = hits(k)
        assert protocol.reading(scores)["decision"] == expected
    scores["flipped"] = hits(2999)
    assert protocol.reading(scores)["decision"] == "inconclusive_controls"
    scores["none"] = scores["window"]
    assert protocol.reading(scores)["decision"] == "undefined"


def test_a100_anchor_fallback():
    anchors = {k: np.zeros(5000, dtype=np.int8) for k in att.BASELINES}
    results = {k: {"hits": v.copy(), "batch": 0.001} for k, v in anchors.items()}
    refs = {k: {"ssdc": [0.0] * 12} for k in ("baseline", "floor", "Cref")}
    results["window"]["hits"][:5] = 1
    assert run.validate_anchors(results, anchors, refs)["window"]["mismatches"] == 5
    results["window"]["hits"][5] = 1
    with pytest.raises(AssertionError):
        run.validate_anchors(results, anchors, refs)
    results["window"]["hits"][5] = 0
    results["floor"]["batch"] = 0.00101
    with pytest.raises(AssertionError):
        run.validate_anchors(results, anchors, refs)


def test_three_model_rule(tmp_path, monkeypatch):
    import json

    from experiments.rope.p4_offsets.controls import verdict

    def clean(n):
        return (np.arange(5000) < n).astype(np.int8)

    anchors = {"baseline": clean(4200), "window": clean(3000), "floor": clean(1200)}
    monkeypatch.setattr(verdict, "read_references", lambda path, name: (anchors, {}))
    for name in att.MODELS:
        folder = tmp_path / name
        folder.mkdir()
        (folder / "manifest.json").write_text(json.dumps({run.OFFICIAL: "synthetic"}))
        refs = {k: {"ssdc": [0.0] * 12} for k in ("baseline", "floor", "Cref")}
        (tmp_path / f"w8_partA_{name}.json").write_text(
            json.dumps({"conditions": refs})
        )
        values = {
            **anchors,
            "both": clean(2800),
            "none": clean(1500),
            "scrambled": clean(1750),
            "flipped": clean(1900),
            "symmetric": clean(2799),
        }
        for k, v in values.items():
            np.savez(folder / (k + ".npz"), hits=v, batch=0.0)
    assert verdict.verdict(tmp_path, tmp_path)["all_three_pass"]
    np.savez(tmp_path / "reg1_gap/flipped.npz", hits=clean(2799), batch=0.0)
    assert not verdict.verdict(tmp_path, tmp_path)["all_three_pass"]


def test_paired_summary_miou():
    from experiments.rope.p4_offsets.controls.report import ARMS, miou

    assert ARMS == (*att.BASELINES, *att.EDITS, *att.EXTENDED)
    matrix = np.array([[10, 0, 0, 10], [10, 10, 10, 10]], dtype=np.uint16)
    np.testing.assert_allclose(miou(matrix), [100, 100 / 3])


def test_staged_slice_order_and_provenance(tmp_path, monkeypatch):
    import json

    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    pytest.importorskip("datasets")
    from experiments.rope.p4_offsets.controls import stage, staged

    (tmp_path / "data").mkdir()
    items = []
    for i, (filename, _) in enumerate(stage.SHARDS):
        p = tmp_path / filename
        pq.write_table(pa.table({"id": np.arange(3572) + 3572 * i}), p)
        items.append((filename, stage.sha(p)))
    with pytest.raises(ValueError, match="pinned"):
        stage.combine(tmp_path, items)
    monkeypatch.setattr(stage, "SHARDS", tuple(items))
    monkeypatch.setattr(staged, "SHARDS", tuple(items))
    stage.combine(tmp_path, items)
    info = staged.verify(tmp_path)
    assert [s["rows"] for s in info["shards"]] == [3572, 1428]
    np.testing.assert_array_equal(
        pq.read_table(tmp_path / "official.parquet")["id"].to_numpy(), np.arange(5000)
    )
    info["shards"].reverse()
    (tmp_path / "official.json").write_text(json.dumps(info))
    with pytest.raises(ValueError, match="validation slice"):
        staged.verify(tmp_path)
    (tmp_path / items[1][0]).write_bytes(b"bad shard")
    with pytest.raises(ValueError, match="digest mismatch"):
        stage.combine(tmp_path, items)


def test_reassemble_held_out_groups(tmp_path, monkeypatch):
    import json

    from experiments.rope.p4_offsets.controls import classification as c

    x = (np.arange(5000) % 3 == 0).astype(np.int8)
    refs = {"window": x}
    singles = {(i, h): x for i in (6, 7, 8) for h in range(6)}
    monkeypatch.setattr(c, "read_references", lambda *_: (refs, singles))
    fold = protocol.split_folds(5000)
    plans = [protocol.groups(x, singles, fold, held) for held in (0, 1)]
    selection = {"held_out_fold": fold.tolist(), "heads_by_held_out_fold": plans}
    path = tmp_path / "selection.json"
    path.write_text(json.dumps(selection))
    for arm in c.ARMS:
        np.savez(tmp_path / f"{arm}.npz", hits=x)
    for label in c.GROUPS:
        for arm in ("none", "both"):
            for held in (0, 1):
                np.savez(tmp_path / f"{label}_{arm}_{held}.npz", hits=x[fold == held])
    np.testing.assert_array_equal(
        c.collect(tmp_path, tmp_path, "small"), np.tile(x, (len(c.NAMES), 1))
    )
    plans[1]["ranked"].pop()
    path.write_text(json.dumps(selection))
    with pytest.raises(ValueError, match="groups changed"):
        c.collect(tmp_path, tmp_path, "small")
