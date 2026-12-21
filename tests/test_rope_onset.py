"""CPU checks of the published switch points, contrasts and per-image overlap."""

import csv
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "project_code/src/experiments/rope/routing_recovery"
RUN = ROOT / "results/runs/imagenet1k_val/rope_interventions/routing_recovery"


def table(name):
    with (RUN / f"onset_{name}.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def miou(cm):
    tn, fp, fn, tp = np.moveaxis(cm.astype(float), -1, 0)
    return 50 * (tn / (tn + fp + fn) + tp / (tp + fp + fn))


def run_standalone(check):
    # Use the same isolated import context as the GPU runner.
    subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), check],
        cwd=SOURCE,
        check=True,
    )


def test_evaluator_shares_process_with_repo_common():
    """The routing directory must never claim the host's common import."""
    from importlib.machinery import PathFinder

    host = SOURCE.parents[1]
    spec = PathFinder.find_spec("common", [str(SOURCE), str(host)])
    assert spec is not None and Path(spec.origin) == host / "common.py"
    run_standalone("coexist")


def check_imports():
    from types import ModuleType

    sentinel = sys.modules["common"] = ModuleType("common")
    import rb7_eval
    import recovery_common
    import window_edit

    assert sys.modules["common"] is sentinel
    assert rb7_eval.TOP is recovery_common.TOP
    assert callable(window_edit.window)


def test_onset_direction_and_cleanup():
    run_standalone("attention")


def check_attention_direction():
    """Change patch rows only. Feed identical inputs to isolate the edit site."""
    import pytest
    import timm
    import torch
    from onset_eval import rope_condition

    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(185)
        m = timm.create_model(
            "vit_small_patch16_rope_224.naver_in1k",
            pretrained=False,
            dynamic_img_size=True,
        ).eval()
        x = torch.randn(2, 3, 64, 64)
        z, rope = m._pos_embed(m.patch_embed(x))
        attention = m.blocks[6].attn
        incoming = torch.randn_like(z)
        unchanged = attention(incoming, rope=rope)
        for condition in ("edit_6_m", "edit_6_cz", "edit_6_neither"):
            with rope_condition(m, "small", condition):
                changed = attention(incoming, rope=rope)
            torch.testing.assert_close(changed[:, 0], unchanged[:, 0], rtol=0, atol=0)
            assert not torch.allclose(changed[:, 1:], unchanged[:, 1:])
        with pytest.raises(ValueError), rope_condition(m, "small", "none"):
            pass
        with (
            pytest.raises(RuntimeError, match="stop"),
            rope_condition(m, "small", "edit_6_m"),
        ):
            raise RuntimeError("stop")
        assert all(not block._forward_pre_hooks for block in m.blocks)
        assert all("forward" not in vars(block.attn) for block in m.blocks)
        with rope_condition(m, "small", "off"):
            actual = m.forward_features(x)
        expected = m.norm_pre(z)
        for block in m.blocks:
            expected = block(expected, rope=None)
        torch.testing.assert_close(actual, m.norm(expected), rtol=0, atol=0)


def test_threshold_direction_and_ties():
    run_standalone("threshold")


def check_threshold():
    """Compare the train-only cutoff search with brute force on repeated scores."""
    import torch
    from onset_threshold import choose_threshold

    rng = np.random.default_rng(14)
    for _ in range(20):
        x = rng.integers(-3, 4, size=60).astype(np.float32)
        fg = rng.random(len(x)) < 0.35
        cutoff, value = choose_threshold(torch.tensor(x), torch.tensor(fg))
        candidates = np.r_[np.nextafter(x.min(), np.float32(-np.inf)), np.unique(x)]
        totals = [np.bincount(2 * fg + (x > k), minlength=4) for k in candidates]
        objective = miou(np.asarray(totals))
        assert cutoff == candidates[np.argmax(objective)]
        np.testing.assert_allclose(value, objective.max())


def test_onset_reproduces_prior_images():
    with (
        np.load(RUN / "onset_pairs.npz") as now,
        np.load(RUN / "paired.npz") as first,
        np.load(RUN / "followup_pairs.npz") as later,
    ):
        for model in ("base", "small"):
            for window, start in (("intact", 0), ("recover", 6)):
                for label in ("clean", "m", "cz", "none"):
                    arm = "normal" if start == 0 else "from_6"
                    if label != "clean":
                        suffix = "neither" if label == "none" else label
                        arm = f"edit_{start}_{suffix}"
                    key = f"{model}_{arm}"
                    previous = f"{model}_{window}_{label}"
                    cm = now[key + "_cm"]
                    assert cm.shape == (3669, 4)
                    np.testing.assert_array_equal(cm[:768], first["pets_" + previous])
                    np.testing.assert_array_equal(
                        cm[1152:1920], later[f"distance_{previous}_cm"]
                    )
                    np.testing.assert_array_equal(
                        now[key + "_correct"], later[f"distance_{previous}_correct"]
                    )
                    if start == 6:
                        gate = f"gate_{model}_{label}"
                        np.testing.assert_array_equal(
                            cm[1920:2688], later[gate + "_cm"]
                        )
                        np.testing.assert_allclose(
                            now[key + "_ssdc"],
                            later[gate + "_ssdc"],
                            rtol=0,
                            atol=1e-10,
                        )


def test_onset_schedule_and_metrics():
    rows = table("scores")
    assert len(rows) == 52
    labels = None
    with np.load(RUN / "onset_pairs.npz") as measurements:
        for row in rows:
            name, arm = row["model"], row["arm"]
            key = f"{name}_{arm}_"
            active = row["active_blocks"]
            blocks = [] if active == "off" else list(map(int, active.split()))
            if arm == "normal":
                assert blocks == list(range(12))
                np.testing.assert_array_equal(
                    measurements[key + "cm"], measurements[key + "refit"]
                )
            elif arm == "off":
                assert not blocks
                for field in ("cm", "refit", "probe", "ssdc", "quarters"):
                    np.testing.assert_array_equal(
                        measurements[key + field],
                        measurements[f"{name}_from_11_{field}"],
                    )
            elif arm.startswith("from_"):
                assert blocks == list(range(int(arm[5:]), 12))
            elif arm.startswith("window_"):
                i = int(arm[7:])
                assert blocks == [*range(i, i + 5), 11]
            elif arm == "without_5":
                assert blocks == [j for j in range(12) if j != 5]
            else:
                assert arm.startswith("edit_")
                assert blocks == list(range(int(arm.split("_")[1]), 12))
            assert (row["edit"] == "unedited") == (not arm.startswith("edit_"))
            for field, col in (("cm", "miou"), ("refit", "miou_refit")):
                cm = measurements[key + field]
                totals = cm.reshape(3669, 2, 2).sum(2)
                if labels is None:
                    labels = totals
                np.testing.assert_array_equal(labels, totals)
                np.testing.assert_allclose(
                    miou(cm.sum(0)), float(row[col]), rtol=0, atol=1e-8
                )
            observed = [
                float(measurements[key + "ssdc"]),
                measurements[key + "correct"].mean() * 100,
                *(measurements[key + "probe"].mean(0) * 100 / 196),
                *measurements[key + "quarters"],
            ]
            columns = [
                "ssdc",
                "top1",
                "exact",
                "row",
                "column",
                *(f"ssdc_q{i}" for i in range(1, 5)),
            ]
            np.testing.assert_allclose(
                observed, [float(row[k]) for k in columns], rtol=0, atol=1e-8
            )


def test_onset_paired_recovery():
    # Pool whole images before forming the nonlinear ratios. Reuse each draw
    # across settings, including the endpoints used for normalization.
    n = 3669
    rng = np.random.default_rng(4132)
    draws = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), size=4000)])
    effects = {
        (r["model"], r["readout"], r["contrast"]): r
        for r in table("effects")
        if r["subset"] == "all"
    }
    with np.load(RUN / "onset_pairs.npz") as pairs:
        for model in ("base", "small"):
            cached = {}
            for field, readout in (("cm", "miou"), ("refit", "miou_refit")):
                keys = (
                    "normal",
                    "off",
                    "from_5",
                    "from_6",
                    "without_5",
                    "edit_6_m",
                    "edit_6_cz",
                )
                data = np.hstack([pairs[f"{model}_{k}_{field}"] for k in keys])
                full, off, five, six, skip, m, cz = miou(
                    (draws @ data).reshape(-1, len(keys), 4)
                ).T
                contrasts = {
                    "normal_minus_off": full - off,
                    "normal_minus_from_5": full - five,
                    "from_6_minus_off": six - off,
                    "block_5_interaction": five - six - full + skip,
                    "edit_6_m_minus_cz": m - cz,
                }
                if field == "cm":
                    contrasts["from_6_fraction"] = (six - off) / (full - off)
                cached[readout] = contrasts
                for key, v in contrasts.items():
                    row = effects[model, readout, key]
                    np.testing.assert_allclose(
                        [v[0], *np.percentile(v[1:], [2.5, 97.5])],
                        [float(row[col]) for col in ("estimate", "low", "high")],
                        rtol=0,
                        atol=1e-6,
                    )
            for key in ("normal_minus_off", "edit_6_m_minus_cz"):
                diff = cached["miou"][key] - cached["miou_refit"][key]
                row = effects[model, "fixed_minus_refit", key]
                np.testing.assert_allclose(
                    [diff[0], *np.percentile(diff[1:], [2.5, 97.5])],
                    [float(row[col]) for col in ("estimate", "low", "high")],
                    rtol=0,
                    atol=1e-6,
                )


def test_onset_rank_correlations():
    rows = {(r["model"], r["arm"]): r for r in table("scores")}
    starts = [f"from_{i}" for i in range(1, 11)]
    groups = {
        "switch": ["normal", *starts, "off"],
        "switch_interior": starts,
        "five_blocks": [*(f"window_{i}" for i in range(6)), "from_6"],
    }
    for r in table("associations"):
        settings = groups[r["schedule"]]
        assert len(settings) == int(r["n_settings"])
        ranks = []
        for col in (r["metric"], r["readout"]):
            x = np.array([float(rows[r["model"], arm][col]) for arm in settings])
            order = np.argsort(x)
            ranks.append([np.flatnonzero(x[order] == v).mean() for v in x])
        np.testing.assert_allclose(
            np.corrcoef(ranks)[0, 1], float(r["rho_with_miou"]), rtol=0, atol=1e-6
        )


def test_onset_shuffles_and_calibration():
    # RB-0 part A, entry 11 of baseline, floor and Cref. The alternate
    # shuffle uses the same first 1000 images but draws once per image.
    source = {
        "base": (0.4551479935, 0.0223978734, 0.3296628991),
        "small": (0.4092291819, 0.0149168458, 0.2442165816),
    }
    with np.load(RUN / "onset_pairs.npz") as data:
        for model, expected in source.items():
            keys = ("normal", "off", "from_6")
            observed = [data[f"{model}_{key}_shuffle"][0, 0] for key in keys]
            np.testing.assert_allclose(observed, expected, rtol=0, atol=1e-4)
        for row in table("shuffles"):
            prefix = row["model"] + "_"
            i = int(row["seed"]) - 20260908
            v = data[prefix + row["arm"] + "_shuffle"][i]
            low = data[prefix + "off_shuffle"][i]
            high = data[prefix + "normal_shuffle"][i]
            names = ("batch", "image", "batch_normalized", "image_normalized")
            np.testing.assert_allclose(
                np.r_[v, (v - low) / (high - low)],
                [float(row[k]) for k in names],
                rtol=0,
                atol=1e-8,
            )
        for row in table("thresholds"):
            prefix = row["model"] + "_" + row["arm"] + "_"
            assert float(data[prefix + "cutoff"]) == float(row["cutoff"])
            for field, col in (
                ("cm", "fixed"),
                ("calibrated", "calibrated"),
                ("refit", "refit"),
            ):
                value = miou(data[prefix + field].sum(0))
                np.testing.assert_allclose(value, float(row[col]), rtol=0, atol=1e-6)


def test_onset_rebuild(tmp_path):
    (tmp_path / "onset_pairs.npz").write_bytes((RUN / "onset_pairs.npz").read_bytes())
    subprocess.run(
        [sys.executable, str(SOURCE / "onset_stats.py"), "--from-pairs"],
        cwd=tmp_path,
        check=True,
    )
    for name in (
        "scores",
        "associations",
        "subsets",
        "effects",
        "shuffles",
        "thresholds",
    ):
        filename = f"onset_{name}.csv"
        with (tmp_path / filename).open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        expected = table(name)
        assert len(rows) == len(expected)
        for a, b in zip(rows, expected):
            assert a.keys() == b.keys()
            for key in a:
                if a[key] != b[key]:
                    np.testing.assert_allclose(
                        float(a[key]), float(b[key]), rtol=0, atol=1e-6
                    )


if __name__ == "__main__":
    sys.path.insert(0, str(SOURCE))
    {"attention": check_attention_direction, "threshold": check_threshold, "coexist": check_imports}[
        sys.argv[1]
    ]()
