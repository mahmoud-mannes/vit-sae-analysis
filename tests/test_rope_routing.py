"""Independent CPU checks for the published RoPE routing comparisons."""

import csv
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "project_code/src/experiments/rope/routing_recovery"
RUN = ROOT / "results/runs/imagenet1k_val/rope_interventions/routing_recovery"


def read_table(name):
    with (RUN / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def lookup(rows, **filters):
    matches = [row for row in rows if all(row[k] == v for k, v in filters.items())]
    assert len(matches) == 1
    return matches[0]


def test_paired_effects():
    # Resample images jointly. Pool counts before computing the two class IoUs.
    for dataset, n in [("pets", 768), ("imagenet", 1024)]:
        rng = np.random.default_rng(4132)
        draws = rng.multinomial(n, np.full(n, 1 / n), size=4000)
        weights = np.vstack([np.ones(n), draws])
        if dataset == "pets":
            table = read_table("dense_effects.csv")
            columns = {"n": "768", "size": "224", "region": "all"}
        else:
            table = read_table("classification_effects.csv")
            columns = {"metric": "acc_pp"}

        labels = None
        with np.load(RUN / "paired.npz", allow_pickle=False) as paired:
            for model in ("small", "base"):
                for window in ("recover", "intact"):
                    scores = {}
                    for arm in ("clean", "none", "cz", "m"):
                        values = paired[f"{dataset}_{model}_{window}_{arm}"]
                        if dataset == "pets":
                            assert values.shape == (n, 4)
                            totals = values.reshape(n, 2, 2).sum(axis=2)
                            if labels is None:
                                labels = totals
                            np.testing.assert_array_equal(totals, labels)
                            tn, fp, fn, tp = (weights @ values).T
                            scores[arm] = 50 * (
                                tp / (tp + fp + fn) + tn / (tn + fp + fn)
                            )
                        else:
                            assert (
                                values.shape == (n,) and np.isin(values, [0, 1]).all()
                            )
                            scores[arm] = (weights @ values) * (100 / n)

                    for a, b in [
                        ("m", "cz"),
                        ("m", "none"),
                        ("cz", "none"),
                        ("m", "clean"),
                    ]:
                        contrast = a.upper() + "-" + (b.upper() if b == "cz" else b)
                        row = lookup(
                            table,
                            model=model,
                            window=window,
                            contrast=contrast,
                            **columns,
                        )
                        diff = scores[a] - scores[b]
                        observed = [diff[0], *np.percentile(diff[1:], [2.5, 97.5])]
                        reported = [float(row[k]) for k in ("estimate", "low", "high")]
                        np.testing.assert_allclose(
                            observed, reported, atol=1e-6, rtol=0
                        )


def test_intervention_identities():
    # Run in the experiment's working directory to isolate standalone script imports.
    subprocess.run(
        [sys.executable, "check_attention.py"],
        cwd=SOURCE,
        check=True,
    )


def assert_interval(row, values):
    reported = [float(row[k]) for k in ("estimate", "low", "high")]
    observed = [values[0], *np.percentile(values[1:], [2.5, 97.5])]
    np.testing.assert_allclose(observed, reported, rtol=0, atol=1e-6)


def bootstrap(n):
    rng = np.random.default_rng(4132)
    return np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), size=4000)])


def test_paired_position_probes():
    table = read_table("position_effects.csv")
    with np.load(RUN / "followup_pairs.npz", allow_pickle=False) as data:
        for split, n in [("test", 200), ("transfer", 1024)]:
            weights = bootstrap(n)
            for name in ("small", "base"):
                for kind in ("frozen", "refit"):
                    arrays = [
                        data[f"probe_{name}_recover_{arm}_{kind}_{split}"]
                        for arm in ("m", "cz")
                    ]
                    assert all(a.shape == (3, n, 3) and a.max() <= 196 for a in arrays)
                    # Average optimizer seeds within the same independently shuffled image.
                    diff = arrays[0].astype(float) - arrays[1]
                    paired = (weights @ diff.mean(axis=0)) * (100 / (n * 196))
                    for i, metric in enumerate(("exact", "row", "col")):
                        row = lookup(
                            table,
                            model=name,
                            window="recover",
                            edit_axis="row",
                            probe=kind,
                            split=split,
                            metric=metric,
                        )
                        assert_interval(row, paired[:, i])


def pooled_miou(w, counts):
    tn, fp, fn, tp = (w @ counts).T
    return 50 * (tn / (tn + fp + fn) + tp / (tp + fn + fp))


def shapley(scores, k):
    # Independent subset-weight formula, without enumerating orders.
    n = len(scores).bit_length() - 1
    return sum(
        (scores[s | (1 << k)] - scores[s]) / (n * math.comb(n - 1, s.bit_count()))
        for s in range(1 << n)
        if not s & (1 << k)
    )


def test_paired_routing_and_offset():
    fresh = read_table("fresh_tasks.csv")
    tables = [read_table("routing_contributions.csv"), read_table("offset_effects.csv")]
    with np.load(RUN / "followup_pairs.npz", allow_pickle=False) as data:
        for metric, label, n in [("miou", "cm", 768), ("top1", "correct", 1024)]:
            weights = bootstrap(n)
            for name in ("small", "base"):
                keys = [f"distance_{name}_recover_{k}" for k in ("cz", "clean", "m")]
                routing = [f"distance_{name}_recover_r2_{i}" for i in range(1, 7)]
                offset = [f"offset_{name}_{i}" for i in range(1, 15)]
                scores = {}
                for key in keys + routing + offset:
                    x = data[f"{key}_{label}"]
                    if metric == "miou":
                        assert x.shape == (768, 4)
                        scores[key] = pooled_miou(weights, x)
                    else:
                        assert x.shape == (1024,) and np.isin(x, (0, 1)).all()
                        scores[key] = (weights @ x) * 100 / n
                row = lookup(
                    fresh, model=name, metric=metric, window="recover", arm="m_minus_cz"
                )
                assert_interval(row, scores[keys[2]] - scores[keys[0]])
                for i, arms in enumerate([routing, offset]):
                    ordered = [scores[k] for k in [keys[0], *arms, keys[1]]]
                    parts = (
                        ["allocation", "local", "distant"]
                        if i == 0
                        else ["mean", "query", "key", "joint"]
                    )
                    for j, part in enumerate(parts):
                        filters = (
                            {"partition": "r2", "component": part}
                            if i == 0
                            else {"contrast": "shapley_" + part}
                        )
                        row = lookup(tables[i], model=name, metric=metric, **filters)
                        assert_interval(row, shapley(ordered, j))


def test_paired_gate_and_fixed_bias():
    table = read_table("gate_effects.csv")
    arms = [
        "none",
        "c",
        "z",
        "cz",
        "m",
        "cm",
        "zm",
        "clean",
        "fixed",
        "mirror",
        "frame",
        "scramble_0",
        "scramble_1",
        "scramble_2",
    ]
    with np.load(RUN / "followup_pairs.npz", allow_pickle=False) as data:
        for metric, label, n in [
            ("miou", "cm", 768),
            ("row", "probe", 1024),
            ("exact", "probe", 1024),
            ("top1", "correct", 5000),
        ]:
            w = bootstrap(n)
            for model in ("small", "base"):
                records = [data[f"gate_{model}_{arm}_{label}"] for arm in arms]
                if metric == "miou":
                    truth = records[0].reshape(n, 2, 2).sum(2)
                    for x in records:
                        np.testing.assert_array_equal(x.reshape(n, 2, 2).sum(2), truth)
                    values = [pooled_miou(w, x) for x in records]
                else:
                    if label == "probe":
                        assert all(x.shape == (3, n, 3) for x in records)
                        index = 0 if metric == "exact" else 1
                        records = [x[:, :, index].mean(0) / 196 for x in records]
                    else:
                        assert all(
                            x.shape == (n,) and np.isin(x, [0, 1]).all()
                            for x in records
                        )
                    values = (w @ np.stack(records, axis=1)).T * (100 / n)
                scores = dict(zip(arms, values))
                scores["scrambled"] = np.mean(values[-3:], axis=0)
                for a, b in [
                    ("m", "cz"),
                    ("c", "z"),
                    ("frame", "none"),
                    ("fixed", "none"),
                    ("fixed", "frame"),
                    ("fixed", "m"),
                    ("fixed", "scrambled"),
                    ("fixed", "mirror"),
                ]:
                    row = lookup(
                        table, model=model, metric=metric, contrast=a + "_minus_" + b
                    )
                    assert_interval(row, scores[a] - scores[b])
                for j, part in enumerate(("c", "z", "m")):
                    row = lookup(
                        table, model=model, metric=metric, contrast="shapley_" + part
                    )
                    assert_interval(row, shapley(values[:8], j))


def test_paired_localization():
    table = read_table("localization.csv")
    with np.load(RUN / "followup_pairs.npz", allow_pickle=False) as data:
        for task, n in [("natural", 767), ("tiles", 768)]:
            w = bootstrap(n)
            for name in ("small", "base"):
                scores = []
                for arm in ("m", "cz"):
                    row = data[f"location_{name}_{task}_recover_{arm}"][:, 0, 0].astype(
                        float
                    )
                    if task == "natural":
                        metric = "mae_pct"
                        target = data[f"target_{name}_natural"][:, 0]
                        scores.append(100 * np.abs(row - target))
                    else:
                        metric = "displacement_fraction"
                        scores.append((row[1::4] - row[::4]) / (4 / 14))
                result = lookup(
                    table,
                    task=task,
                    model=name,
                    readout="mean",
                    window="recover",
                    arm="m_minus_cz",
                    axis="row",
                    metric=metric,
                )
                assert_interval(result, w @ (scores[0] - scores[1]) / n)


def test_paired_scale_transfer():
    table = read_table("scale_effects.csv")
    w = bootstrap(768)
    with np.load(RUN / "followup_pairs.npz", allow_pickle=False) as data:
        for name in ("small", "base"):
            reference = {}
            truth = data[f"gate_{name}_clean_cm"].reshape(768, 2, 2).sum(2)
            for size in (224, 320, 448):
                scores = {}
                for arm in ("none", "m", "cz", "fixed", "scaled", "mirror"):
                    if size == 224:
                        actual = arm if arm != "scaled" else "fixed"
                        counts = data[f"gate_{name}_{actual}_cm"]
                    else:
                        counts = data[f"scale_{name}_{size}_{arm}"]
                    np.testing.assert_array_equal(
                        counts.reshape(768, 2, 2).sum(2), truth
                    )
                    scores[arm] = pooled_miou(w, counts)
                for a, b in [
                    ("m", "cz"),
                    ("fixed", "none"),
                    ("fixed", "m"),
                    ("fixed", "scaled"),
                    ("fixed", "mirror"),
                ]:
                    key = f"{a}_minus_{b}"
                    diff = scores[a] - scores[b]
                    match = {"model": name, "size": str(size), "contrast": key}
                    assert_interval(lookup(table, **match, comparison="level"), diff)
                    if size == 224:
                        reference[key] = diff
                    else:
                        assert_interval(
                            lookup(table, **match, comparison="change_from_224"),
                            diff - reference[key],
                        )


def test_paired_intact_correction():
    table = read_table("intact_effects.csv")
    with np.load(RUN / "followup_pairs.npz", allow_pickle=False) as data:
        for n, metric, label in [(768, "miou", "cm"), (1024, "top1", "correct")]:
            w = bootstrap(n)
            for model in ("small", "base"):
                for size in ("224", "320", "448"):
                    for window in ("recover", "intact"):
                        scores = {}
                        for arm in ("clean", "rescaled", "reverse"):
                            x = data[
                                f"intactbias_{model}_{size}_{window}_{arm}_{label}"
                            ]
                            if size == "224" and arm == "clean":
                                ref = data[f"distance_{model}_{window}_clean_{label}"]
                                np.testing.assert_array_equal(x, ref)
                            scores[arm] = (
                                pooled_miou(w, x)
                                if label == "cm"
                                else 100 * (w @ x) / n
                            )
                        for arm in ("rescaled", "reverse"):
                            row = lookup(
                                table,
                                model=model,
                                size=size,
                                window=window,
                                metric=metric,
                                contrast=arm + "_minus_clean",
                            )
                            assert_interval(row, scores[arm] - scores["clean"])


def test_grid_profile_from_relative_bias():
    by_head = {}
    for r in read_table("bias_terms.csv"):
        key = (r["model"], r["block"], r["head"])
        by_head.setdefault(key, {"offset": {}, "frame": {}})[r["term"]][
            int(r["index"])
        ] = float(r["logit"])
    assert len(by_head) == 12
    for values in by_head.values():
        bias = values["offset"]
        assert len(bias) == 27 and abs(bias[0]) < 1e-4
        sums = np.array(
            [sum(math.exp(bias[q - k]) for k in range(14)) for q in range(14)]
        )
        actual = np.array([values["frame"][q] for q in range(14)])
        np.testing.assert_allclose(
            np.log(sums) - np.log(sums).mean(), actual, atol=1e-9
        )


def test_followup_identities():
    subprocess.run([sys.executable, "check_followup.py"], cwd=SOURCE, check=True)
