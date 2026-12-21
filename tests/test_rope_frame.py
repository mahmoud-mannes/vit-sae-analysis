"""Cross-check the two frame references and the public Phase 1 replay."""

import csv
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "project_code/src/experiments/rope/routing_recovery"
RUN = ROOT / "results/runs/imagenet1k_val/rope_interventions/routing_recovery"


def test_frame_mechanics():
    subprocess.run(
        [sys.executable, str(Path(__file__).resolve())], cwd=SOURCE, check=True
    )


def direct():
    import frame_conflict as conflict
    import frame_edit as edit
    import frame_extra as extra
    import frame_run as run
    import frame_stats as stats
    import timm
    import torch
    from timm.layers import apply_rot_embed_cat as rotate

    torch.set_num_threads(2)
    torch.manual_seed(413)
    m = timm.create_model(
        "vit_small_patch16_rope_224.naver_in1k", pretrained=False, dynamic_img_size=True
    ).eval()
    with torch.no_grad():
        x = torch.randn(1, 3, 224, 224)
        _, r = m._pos_embed(m.patch_embed(x))
        pos = torch.tensor([[0, 0], [3, 4], [1, 2], [6, 0]])
        ph = edit.shift_phase(r, pos)
        torch.testing.assert_close(
            ph[:, 0, 0], r[pos[:, 0] * 14 + pos[:, 1]], atol=2e-6, rtol=1e-5
        )
        q, k, v = torch.randn(3, 4, 2, 197, 64)

        def rot(z):
            return torch.cat((z[:, :, :1], rotate(z[:, :, 1:], r)), 2)

        Q, K = rot(q), rot(k)
        plain = (q @ k.transpose(-1, -2)) / 8
        both = (Q @ K.transpose(-1, -2)) / 8
        for mode in ("mz", "cr", "c", "z"):
            logits = plain.clone()
            if "r" in mode:
                logits[:, :, :1] = both[:, :, :1]
            if "c" in mode:
                logits[:, :, 1:, :1] = both[:, :, 1:, :1]
            # For Z only, shift all patch scores equally so the sum of
            # exponentials matches the rotated scores without changing ratios.
            if "m" in mode:
                logits[:, :, 1:, 1:] = both[:, :, 1:, 1:]
            elif "z" in mode:
                logits[:, :, 1:, 1:] += (
                    both[:, :, 1:, 1:].exp().sum(-1, keepdim=True)
                    / plain[:, :, 1:, 1:].exp().sum(-1, keepdim=True)
                ).log()
            torch.testing.assert_close(
                edit.custom(q, k, v, r, mode),
                logits.softmax(-1) @ v,
                rtol=2e-5,
                atol=2e-6,
            )
        shift = extra.positions(3)
        normal = edit.shifted(q, k, v, r, shift * 0)
        shifted_both = edit.shifted(q, k, v, r, shift)
        for direction in ("query", "key"):
            hybrid = conflict.separate(q, k, v, r, shift, direction=direction)
            cls, patches = (
                (shifted_both, normal)
                if direction == "query"
                else (normal, shifted_both)
            )
            torch.testing.assert_close(hybrid[:, :, 0], cls[:, :, 0])
            torch.testing.assert_close(hybrid[:, :, 1:], patches[:, :, 1:])
        torch.testing.assert_close(
            edit.shifted(q, k, v, r, shift, True),
            both.softmax(-1) @ v,
            rtol=3e-5,
            atol=2e-6,
        )

        # The opposite phase on patches is equivalent to moving only CLS.
        def relative(z):
            return torch.cat(
                (z[:, :, :1], rotate(z[:, :, 1:], edit.shift_phase(r, -shift))), 2
            )

        shifted = (relative(Q) @ relative(K).transpose(-1, -2)) / 8
        torch.testing.assert_close(
            edit.shifted(q, k, v, r, shift),
            shifted.softmax(-1) @ v,
            rtol=3e-5,
            atol=2e-6,
        )
        prior = torch.randn(1, 2, 196, 196)
        d, a = edit.split_bias(prior, 14)
        torch.testing.assert_close(d + a, prior, atol=1e-6, rtol=0)
        torch.testing.assert_close(d[:, :, 0, 1], d[:, :, 0, 14])
        torch.testing.assert_close(d, d.transpose(-2, -1))
        torch.testing.assert_close(
            edit.custom(q, k, v, r, "dax", (d, a)),
            both.softmax(-1) @ v,
            rtol=3e-5,
            atol=2e-6,
        )
        for fill in ("neutral", "color"):
            for radius in (0, 1, 2, 3):
                tile = extra.canvas(x, radius, fill)
                patches = (
                    tile.unfold(2, 16, 16)
                    .unfold(3, 16, 16)
                    .permute(0, 2, 3, 1, 4, 5)
                    .reshape(4, 196, -1)
                )
                fingerprint = (patches * torch.randn(768)).sum(-1).sort(dim=1).values
                torch.testing.assert_close(
                    fingerprint, fingerprint[:1].expand_as(fingerprint)
                )
        mask = torch.zeros(2, 224, 224, dtype=torch.long)
        mask[0, 10:30, 110:130] = 1
        targets, valid = run.targets(mask)
        assert valid.tolist() == [True, False]
        torch.testing.assert_close(
            targets[0], torch.tensor([[20.0, 120.0]]).repeat(2, 1) / 224
        )
        # Ordering can remain perfect while all predictions miss the midline.
        t = 0.5 + extra.positions(2).numpy() / 14
        p = (t[None, :, None, :] * 0.2 + 0.1).repeat(3, 0).repeat(2, 2)
        raw = stats.metrics(p)
        np.testing.assert_allclose(raw["order_pct"], 100)
        np.testing.assert_allclose(raw["side_pct"], 50)
        np.testing.assert_allclose(raw["movement_pct"], 20)
        np.testing.assert_allclose(
            stats.metrics(p, fit=stats.calibrate(p))["mae_patches"], 0, atol=1e-10
        )


def test_frame_matches_previous():
    with (
        np.load(RUN / "frame_pairs.npz") as f,
        np.load(RUN / "window_pairs.npz") as prev,
    ):
        for name in ("small", "base"):
            for key in ("m", "gr", "mgr", "off", "mr", "mg", "g", "r"):
                prefix = "full_mgr" if key == "mgr" else "short_" + key
                np.testing.assert_array_equal(
                    f[f"{name}_{prefix}_cm"], prev[f"{name}_{key}_cm"][2688:3456]
                )
                np.testing.assert_array_equal(
                    f[f"{name}_full_{key}_cm"], prev[f"{name}_long_{key}_cm"][2688:3456]
                )
            np.testing.assert_array_equal(
                f[f"{name}_intact_cm"], prev[f"{name}_intact_mgr_cm"][2688:3456]
            )
            np.testing.assert_array_equal(
                f[f"{name}_refit_intact_p2"], f[f"{name}_intact_test"]
            )
            for j, arm in enumerate(("intact", "full_mgr", "full_off")):
                raw = f[f"{name}_{arm}_original"]
                assert raw.shape == (768, 4, 2, 2)
                if j == 2:
                    assert np.abs(raw - raw[:, :1]).max() < 1e-4
            for fill in ("neutral", "color"):
                for radius in (1, 3):
                    prefix = f"{name}_{fill}_p{radius}_"
                    np.testing.assert_allclose(
                        f[prefix + "global"], f[prefix + "aligned"], atol=1e-4, rtol=0
                    )
                    off = f[prefix + "off"]
                    assert np.abs(off - off[:, :1]).max() < 1e-4
    with (
        (RUN / "localization.csv").open(encoding="utf8") as src,
        (RUN / "frame_tiles.csv").open(encoding="utf8") as cur,
    ):
        ref = {
            (
                r["model"],
                r["window"],
                r["arm"],
                r["readout"],
                r["axis"],
                r["metric"],
            ): float(r["estimate"])
            for r in csv.DictReader(src)
            if r["task"] == "tiles"
        }
        for r in csv.DictReader(cur):
            if r["split"] != "original" or r["axis"] == "both":
                continue
            arm = "floor" if r["arm"] == "full_off" else "clean"
            window = "intact" if r["arm"] == "intact" else "recover"
            for metric, old, factor in (
                ("side_pct", "side_accuracy", 1),
                ("order_pct", "order_accuracy", 1),
                ("movement_pct", "displacement_fraction", 100),
            ):
                key = (r["model"], window, arm, r["readout"], r["axis"], old)
                assert abs(float(r[metric]) - factor * ref[key]) < 1e-4


def test_frame_marginal_effects():
    # Check the mean across all six insertion orders with an independent
    # computation from the eight segmentation results.
    import itertools

    with (RUN / "frame_seg.csv").open(encoding="utf8") as f:
        scores = {
            (r["model"], r["arm"]): float(r["estimate"]) for r in csv.DictReader(f)
        }
    with (RUN / "frame_effects.csv").open(encoding="utf8") as f:
        effects = {
            (r["model"], r["contrast"]): float(r["estimate"])
            for r in csv.DictReader(f)
            if r["metric"] == "miou"
        }
    for model in ("base", "small"):
        values = {k: [] for k in "dax"}
        for order in itertools.permutations("dax"):
            before = scores[model, "full_gr"]
            for i, term in enumerate(order):
                key = (
                    "".join(k for k in "dax" if k in order[: i + 1])
                    if i < 2
                    else "full_mgr"
                )
                after = scores[model, key]
                values[term].append(after - before)
                before = after
        for term, deltas in values.items():
            assert abs(np.mean(deltas) - effects[model, "order_average_" + term]) < 1e-6


def test_frame_replay(tmp_path):
    (tmp_path / "frame_pairs.npz").write_bytes((RUN / "frame_pairs.npz").read_bytes())
    subprocess.run(
        [sys.executable, str(SOURCE / "frame_stats.py"), "--from-pairs"],
        cwd=tmp_path,
        check=True,
    )
    for stem in ("seg", "tiles", "edge", "natural", "refit", "effects", "conflict"):
        filename = "frame_" + stem + ".csv"
        with (
            (RUN / filename).open(encoding="utf8") as f,
            (tmp_path / filename).open(encoding="utf8") as g,
        ):
            for a, b in zip(csv.DictReader(f), csv.DictReader(g), strict=True):
                assert a.keys() == b.keys()
                for k, v in a.items():
                    if v != b[k]:
                        np.testing.assert_allclose(
                            float(v), float(b[k]), rtol=0, atol=1e-6
                        )


if __name__ == "__main__":
    sys.path.insert(0, str(SOURCE))
    direct()
