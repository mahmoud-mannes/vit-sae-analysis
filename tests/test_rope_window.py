"""Check the three attention directions, native endpoints and paired data."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "project_code/src/experiments/rope/routing_recovery"
RUN = ROOT / "results/runs/imagenet1k_val/rope_interventions/routing_recovery"


def test_window_attention():
    subprocess.run(
        [sys.executable, str(Path(__file__).resolve())], cwd=SOURCE, check=True
    )


def direct():
    import pytest
    import timm
    import torch
    from timm.layers import apply_rot_embed_cat
    from window_check import through_last
    from window_edit import ARMS, window

    torch.manual_seed(249)
    torch.set_num_threads(2)
    m = timm.create_model(
        "vit_small_patch16_rope_224.naver_in1k", pretrained=False, dynamic_img_size=True
    ).eval()
    with torch.no_grad():
        x = torch.randn(2, 3, 64, 64)
        z, r = m._pos_embed(m.patch_embed(x))
        clean = m(x)
        a = m.blocks[6].attn
        u = torch.randn_like(z)
        b, t, d = u.shape
        q, k, v = (
            a.qkv(u).reshape(b, t, 3, a.num_heads, -1).permute(2, 0, 3, 1, 4).unbind(0)
        )
        q, k = a.q_norm(q), a.k_norm(k)

        def rotated(w):
            return torch.cat([w[:, :, :1], apply_rot_embed_cat(w[:, :, 1:], r)], dim=2)

        on = ((rotated(q) * a.scale) @ rotated(k).transpose(-1, -2)).softmax(-1)
        off = ((q * a.scale) @ k.transpose(-1, -2)).softmax(-1)
        for arm in ARMS:
            # Reconstruct each full probability vector independently, then apply V.
            exp = on.clone()
            use = [0, 3]
            gate = (on if "g" in arm else off)[:, use, 1:, :1]
            mixture = (on if "m" in arm else off)[:, use, 1:, 1:]
            exp[:, use, 0] = (on if "r" in arm else off)[:, use, 0]
            exp[:, use, 1:, :1] = gate
            exp[:, use, 1:, 1:] = (1 - gate) * mixture / mixture.sum(-1, keepdim=True)
            y = a.proj(a.norm((exp @ v).transpose(1, 2).reshape(b, t, d)))
            with window(m, "small", arm, [(6, h) for h in use]):
                actual = a(u, rope=r)
            torch.testing.assert_close(actual, y, atol=2e-6, rtol=1e-5)
            with window(m, "small", arm):
                actual = (
                    m.blocks[6](u, rope=r) if arm in ("mgr", "off") else a(u, rope=r)
                )
            if arm in ("mgr", "off"):
                torch.testing.assert_close(
                    actual, m.blocks[6](u, rope=r if arm == "mgr" else None)
                )
            else:
                torch.testing.assert_close(
                    actual[:, 0],
                    a(u, rope=r if "r" in arm else None)[:, 0],
                    atol=2e-6,
                    rtol=1e-5,
                )
        with pytest.raises(ValueError), window(m, "small", "gr", [(9, 1)]):
            pass
        for context, start in ((window, 9), (through_last, 12)):
            with context(m, "small", "off"):
                result = m.forward_features(x)
            expected = m.norm_pre(z)
            for i, block in enumerate(m.blocks):
                expected = block(expected, rope=r if i >= start else None)
            torch.testing.assert_close(result, m.norm(expected), rtol=0, atol=0)
        # The long adapter also edits the classifier's last attention, which
        # the segmentation tap cannot see. Check both CLS directions there.
        a_last = m.blocks[11].attn
        for arm in ("m", "gr"):
            with through_last(m, "small", arm):
                actual = a_last(u, rope=r)
            expected_cls = a_last(u, rope=r if arm == "gr" else None)[:, 0]
            torch.testing.assert_close(actual[:, 0], expected_cls, atol=2e-6, rtol=1e-5)
        with window(m, "small", "mgr", early_on=True):
            torch.testing.assert_close(m(x), clean, rtol=0, atol=0)
        with pytest.raises(RuntimeError, match="unwind"), window(m, "small", "m"):
            raise RuntimeError("unwind")
        assert all(
            not block._forward_pre_hooks and "forward" not in vars(block.attn)
            for block in m.blocks
        )
        torch.testing.assert_close(m(x), clean, rtol=0, atol=0)


def test_window_endpoints():
    with (
        np.load(RUN / "onset_pairs.npz") as old,
        np.load(RUN / "window_pairs.npz") as new,
    ):
        for model in ("small", "base"):
            np.testing.assert_array_equal(
                new[f"{model}_long_off_cm"], old[f"{model}_off_cm"]
            )
            for arm, previous in (
                ("mgr", "from_6"),
                ("off", "from_9"),
                ("intact_mgr", "normal"),
                ("block6_off", "from_7"),
            ):
                x = f"{model}_{arm}_"
                y = f"{model}_{previous}_"
                for key in ("cm", "correct", "probe"):
                    np.testing.assert_array_equal(new[x + key], old[y + key])
                if arm in ("mgr", "off"):
                    np.testing.assert_array_equal(new[x + "refit"], old[y + "refit"])
                np.testing.assert_allclose(new[x + "ssdc"], old[y + "ssdc"], atol=2e-6)
                np.testing.assert_allclose(
                    new[x + "rb0"], old[y + "shuffle"][0, 0], atol=2e-6
                )


def test_window_sets():
    groups = json.loads((RUN / "window_groups.json").read_text())
    orders = json.loads((SOURCE / "window_ranks.json").read_text())
    for model, n in (("base", 12), ("small", 6)):
        g = groups[model]
        assert sorted(map(tuple, orders[model])) == [
            (b, h) for b in (6, 7, 8) for h in range(n)
        ]
        for k in (n // 2, n, n + n // 2):
            assert g[f"spatial{k}"] == orders[model][:k]
            assert len(set(map(tuple, g[f"task{k}"]))) == k
        for i in range(8):
            assert sorted(b for b, _ in g[f"random{i}"]) == sorted(
                b for b, _ in g[f"task{n}"]
            )
    path = RUN.parent / "rb0" / "w8_singles_ssdc.csv"
    if path.exists():
        with path.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        for model, alias in (("base", "naver"), ("small", "small")):
            pool = [
                v for v in rows if v["model"] == alias and 6 <= int(v["block"]) <= 8
            ]
            assert orders[model] == [
                [int(v["block"]), int(v["head"])]
                for v in sorted(pool, key=lambda v: -float(v["cost_b11"]))
            ]


def test_window_replay(tmp_path):
    for name in ("window_groups.json", "window_pairs.npz"):
        (tmp_path / name).write_bytes((RUN / name).read_bytes())
    subprocess.run(
        [sys.executable, str(SOURCE / "window_stats.py"), "--from-pairs"],
        cwd=tmp_path,
        check=True,
    )
    for name in (
        "window_scores.csv",
        "window_effects.csv",
        "window_ranking.csv",
        "window_check.csv",
    ):
        with (
            (RUN / name).open(encoding="utf-8") as f,
            (tmp_path / name).open(encoding="utf-8") as g,
        ):
            for a, b in zip(csv.DictReader(f), csv.DictReader(g), strict=True):
                assert a.keys() == b.keys()
                for k, v in a.items():
                    if v != b[k]:
                        np.testing.assert_allclose(
                            float(v), float(b[k]), atol=1e-6, rtol=0
                        )


if __name__ == "__main__":
    sys.path.insert(0, str(SOURCE))
    direct()
