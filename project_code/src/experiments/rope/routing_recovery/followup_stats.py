"""CPU analysis of the position, localization and distance follow-ups."""

from itertools import permutations
from pathlib import Path

import numpy as np
from stats import avg, iou, load, save, verify, weights

MODELS = ("small", "base")
WINDOWS = ("recover", "intact")
MEASURES = ("exact", "row", "col")
PARTITIONS = ("r2", "random", "r1", "r4")


def summarize(rows, meta, value):
    # Suppress machine-level noise at half-way decimal ties in the text export.
    # Paired arrays and computations above the display layer keep full precision.
    lo, hi = np.percentile(value[1:], [2.5, 97.5])
    estimate, low, high = np.round(np.round([value[0], lo, hi], 11), 7)
    rows.append({**meta, "estimate": estimate, "low": low, "high": high})


def positions(root, paired):
    rows, effects, seeds = [], [], []
    for model in MODELS:
        for window in WINDOWS:
            folder = root / "coords" / model / window
            names = ["clean", "m", "cz", "none", "col_m", "col_cz"]
            if window == "recover":
                names += ["range", "within", "floor", "random_labels"]
            estimates = {}
            for arm in names:
                info = load(folder / (arm + ".json"))
                verify(info["source"])
                expected = (
                    [0, 1, 2]
                    if window == "recover" and arm in ("clean", "m", "cz")
                    else [0]
                )
                assert info["seeds"] == expected
                with np.load(folder / (arm + ".npz")) as record:
                    for kind in ("frozen", "refit"):
                        if arm == "random_labels" and kind == "frozen":
                            continue
                        for split, suffix, n in (
                            ("test", "", 200),
                            ("transfer", "_extra", 1024),
                        ):
                            counts = record[kind + suffix]
                            assert counts.shape == (len(expected), n, 3)
                            assert counts.max() <= 196
                            if arm == "clean":
                                assert np.array_equal(counts, record["frozen" + suffix])
                            values = avg(counts.mean(axis=0) * (100 / 196))
                            estimates[(arm, kind, split)] = values
                            if arm in ("m", "cz", "clean", "none"):
                                paired[
                                    f"probe_{model}_{window}_{arm}_{kind}_{split}"
                                ] = counts
                            meta = {
                                "model": model,
                                "window": window,
                                "arm": arm,
                                "probe": kind,
                                "split": split,
                            }
                            for idx, metric in enumerate(MEASURES):
                                summarize(
                                    rows,
                                    {
                                        **meta,
                                        "metric": metric,
                                        "n": n,
                                        "seeds": len(expected),
                                    },
                                    values[:, idx],
                                )
                            if len(expected) > 1:
                                for seed in expected:
                                    scores = counts[seed].mean(0) * (100 / 196)
                                    seeds.append(
                                        {
                                            **meta,
                                            "seed": seed,
                                            **dict(zip(MEASURES, scores)),
                                        }
                                    )
            for axis, prefix in (("row", ""), ("col", "col_")):
                for kind in ("frozen", "refit"):
                    for split in ("test", "transfer"):
                        delta = (
                            estimates[(prefix + "m", kind, split)]
                            - estimates[(prefix + "cz", kind, split)]
                        )
                        for idx, metric in enumerate(MEASURES):
                            meta = {
                                "model": model,
                                "window": window,
                                "edit_axis": axis,
                                "probe": kind,
                                "split": split,
                                "metric": metric,
                            }
                            summarize(effects, meta, delta[:, idx])
    save("position_readouts", rows)
    save("position_effects", effects)
    save("position_seeds", seeds)


def localization_scores(pred, y, task):
    """One row per independent source image, never per pixel or placement."""
    if task == "natural":
        err = 100 * np.abs(pred.astype(float) - y[:, None])
        return {"mae_pct": err}
    p = pred.reshape(-1, 4, 2, 2).astype(float)
    low = np.stack((p[:, 0, :, 0], p[:, 2, :, 1]), -1)
    high = np.stack((p[:, 1, :, 0], p[:, 3, :, 1]), -1)
    displacement = (high - low) * 14 / 4
    accuracy = 50 * ((low < 0.5).astype(float) + (high >= 0.5))
    tied = np.abs(high - low) < 1e-4
    return {
        "displacement_fraction": displacement,
        "side_accuracy": accuracy,
        "order_accuracy": 100 * np.where(tied, 0.5, high > low),
    }


def localization(root, paired):
    rows = []
    for model in MODELS:
        for task in ("natural", "tiles"):
            folder = root / "localize" / model / task
            verify(load(folder / "sources.json"))
            const = np.asarray(load(folder / "fit.json")["constant"])
            for window in WINDOWS:
                d = folder / window
                with np.load(d / "labels.npz") as record:
                    y, ids = record["y"], record["ids"]
                if task == "tiles":
                    assert np.array_equal(ids, np.arange(768).repeat(4))
                else:
                    assert len(np.unique(ids)) == len(ids)
                paired[f"target_{model}_{task}"] = y
                estimates = {}
                for arm in [
                    "constant",
                    "clean",
                    "m",
                    "cz",
                    "none",
                    "col_m",
                    "col_cz",
                ] + (["range", "within", "floor"] if window == "recover" else []):
                    if arm == "constant":
                        pred = np.broadcast_to(const, (len(y), 2, 2))
                    else:
                        with np.load(d / (arm + ".npz")) as f:
                            pred = f["pred"]
                        assert pred.shape == (len(y), 2, 2)
                        if arm in ("clean", "m", "cz", "none", "floor"):
                            paired[f"location_{model}_{task}_{window}_{arm}"] = pred
                    for metric, data in localization_scores(pred, y, task).items():
                        vals = avg(data.reshape(len(data), 4)).reshape(-1, 2, 2)
                        estimates.setdefault(metric, {})[arm] = vals
                for metric, scores in estimates.items():
                    scores["m_minus_cz"] = scores["m"] - scores["cz"]
                    scores["clean_minus_constant"] = (
                        scores["clean"] - scores["constant"]
                    )
                    scores["col_m_minus_cz"] = scores["col_m"] - scores["col_cz"]
                    for arm, vals in scores.items():
                        for i, readout in enumerate(("mean", "cls")):
                            for j, axis in enumerate(("row", "col")):
                                meta = {
                                    "model": model,
                                    "task": task,
                                    "window": window,
                                    "arm": arm,
                                    "readout": readout,
                                    "axis": axis,
                                    "metric": metric,
                                }
                                summarize(rows, meta, vals[:, i, j])
    save("localization", rows)


def contributions(utility):
    """Average marginal effects over every ordering of a complete factorial."""
    n = len(utility).bit_length() - 1
    assert n in (3, 4) and 2**n == len(utility)
    result = np.zeros((n,) + utility[0].shape, dtype=float)
    orders = list(permutations(range(n)))
    for order in orders:
        before = 0
        for i in order:
            after = before | (1 << i)
            result[i] += (utility[after] - utility[before]) / len(orders)
            before = after
    np.testing.assert_allclose(result.sum(0), utility[-1] - utility[0], atol=1e-9)
    return result


def utilities(f):
    cm, correct = f["cm"], f["correct"]
    assert cm.shape == (768, 4) and correct.shape == (1024,)
    scores = {
        "miou": iou(weights(768) @ cm),
        "top1": 100 * avg(correct),
        "neg_row_mae": -100 * avg(f["error"][:, 0]),
    }
    if "ssdc" in f:
        scores["ssdc"] = np.asarray([float(f["ssdc"])])
        probe = avg(f["probe"] / 1.96)
        scores.update({metric: probe[:, i] for i, metric in enumerate(MEASURES)})
    return scores


def report_effect(rows, meta, v):
    if len(v) == 1:
        rows.append({**meta, "estimate": v[0], "low": "", "high": ""})
    else:
        summarize(rows, meta, v)


def distance(root, paired):
    fresh, effects, arms = [], [], []
    with np.load(root / "centroid_baseline.npz") as data:
        paired["distance_constant"] = data["distance"]
        baseline = -100 * avg(data["distance"][:, 0])
    for model in MODELS:
        folder = root / "distance" / model
        verify(load(folder / "sources.json"))
        for window in WINDOWS:
            d = folder / window
            assert max(load(d / "endpoints.json").values()) < 1e-4
            files = sorted(d.glob("*.npz"))
            assert len(files) == (28 if window == "recover" else 4)
            scores = {}
            targets = None
            for path in files:
                arm = path.stem
                with np.load(path) as f:
                    labels = f["cm"].reshape(-1, 2, 2).sum(axis=-1)
                    if targets is None:
                        targets = labels
                    np.testing.assert_array_equal(targets, labels)
                    values = utilities(f)
                    scores[arm] = values
                    arms.append(
                        dict(
                            model=model,
                            window=window,
                            arm=arm,
                            **{k: round(float(v[0]), 10) for k, v in values.items()},
                        )
                    )
                    if arm in ("clean", "m", "cz", "none") or arm.startswith("r2_"):
                        for key in ("cm", "correct", "error"):
                            paired[f"distance_{model}_{window}_{arm}_{key}"] = f[key]
            for metric in ("miou", "top1", "neg_row_mae"):
                for arm in ("clean", "m", "cz", "none", "m_minus_cz"):
                    value = (
                        scores["m"][metric] - scores["cz"][metric]
                        if arm == "m_minus_cz"
                        else scores[arm][metric]
                    )
                    summarize(
                        fresh,
                        {
                            "model": model,
                            "window": window,
                            "metric": metric,
                            "arm": arm,
                        },
                        value,
                    )
            for arm, value in [
                ("constant", baseline),
                ("clean_minus_constant", scores["clean"]["neg_row_mae"] - baseline),
            ]:
                summarize(
                    fresh,
                    {
                        "model": model,
                        "window": window,
                        "metric": "neg_row_mae",
                        "arm": arm,
                    },
                    value,
                )
            if window != "recover":
                continue
            for partition in PARTITIONS:
                keys = ["cz"] + [f"{partition}_{i}" for i in range(1, 7)] + ["clean"]
                for metric in scores["cz"]:
                    util = [scores[key][metric] for key in keys]
                    a, local, far = contributions(util)
                    for label, v in zip(
                        (
                            "allocation",
                            "local",
                            "distant",
                            "local_minus_distant",
                            "total",
                        ),
                        (a, local, far, local - far, util[7] - util[0]),
                    ):
                        meta = {
                            "model": model,
                            "partition": partition,
                            "metric": metric,
                            "component": label,
                        }
                        report_effect(effects, meta, v)
    save("fresh_tasks", fresh)
    save("routing_contributions", effects)
    save("routing_arms", arms)


def offset(root, paired):
    rows, arms = [], []
    for model in MODELS:
        d = root / "offset" / model
        verify(load(d / "sources.json"))
        assert max(load(d / "endpoints.json").values()) < 1e-4
        parent = root / "distance" / model / "recover"
        files = {"0": parent / "cz.npz", "15": parent / "clean.npz"}
        for code in [*range(1, 15), "even", "odd", "scrambled"]:
            files[str(code)] = d / (str(code) + ".npz")
        scores = {}
        for arm, path in files.items():
            with np.load(path) as record:
                scores[arm] = utilities(record)
                if arm not in ("0", "15"):
                    for key in ("cm", "correct"):
                        paired[f"offset_{model}_{arm}_{key}"] = record[key]
                arms.append(
                    dict(
                        model=model,
                        arm=arm,
                        **{k: round(float(v[0]), 10) for k, v in scores[arm].items()},
                    )
                )
        for metric in scores["0"]:
            utility = [scores[str(i)][metric] for i in range(16)]
            for name, v in zip(
                ("mean", "query", "key", "joint"), contributions(utility)
            ):
                report_effect(
                    rows,
                    {"model": model, "metric": metric, "contrast": "shapley_" + name},
                    v,
                )
            for key, other in [
                ("1", "0"),
                ("15", "1"),
                ("15", "14"),
                ("1", "scrambled"),
                ("even", "0"),
                ("odd", "0"),
                ("15", "0"),
            ]:
                report_effect(
                    rows,
                    {
                        "model": model,
                        "metric": metric,
                        "contrast": key + "_minus_" + other,
                    },
                    scores[key][metric] - scores[other][metric],
                )
    save("offset_arms", arms)
    save("offset_effects", rows)


def gate(root, paired):
    """Vectorize across arms so 5,000-image bootstrap weights are built only once."""
    factorial = ["none", "c", "z", "cz", "m", "cm", "zm", "clean"]
    keys = (
        factorial
        + ["fixed", "fixed_cz", "mirror", "frame"]
        + [f"{k}_{i}" for k in ("scramble", "frame") for i in range(3)]
    )
    contrasts = [
        ("fixed", "none"),
        ("fixed", "m"),
        ("fixed", "mirror"),
        ("fixed", "frame"),
        ("mirror", "none"),
        ("clean", "none"),
        ("fixed", "scrambled"),
        ("fixed_cz", "cz"),
        ("fixed_cz", "clean"),
        ("m", "cz"),
        ("m", "none"),
        ("m", "clean"),
        ("cz", "none"),
        ("c", "z"),
        ("cm", "zm"),
        ("c", "none"),
        ("z", "none"),
        ("frame", "none"),
        ("frame", "z"),
        ("frame", "permuted_frame"),
    ]
    arms, effects = [], []
    for model in MODELS:
        folder = root / "gate" / model
        verify(load(folder / "sources.json"))
        assert load(folder / "endpoints.json")["offset_relative_error"] < 1e-4
        records = []
        for key in keys:
            with np.load(folder / (key + ".npz"), allow_pickle=False) as f:
                record = dict(f)
            for label, values in record.items():
                if label != "constant":
                    paired[f"gate_{model}_{key}_{label}"] = values
            records.append(record)

        def stack(label, records=records):
            return np.stack([d[label] for d in records], axis=1)

        cm, correct, probes = stack("cm"), stack("correct"), stack("probe")
        assert cm.shape == (768, len(keys), 4) and correct.shape == (5000, len(keys))
        assert probes.shape == (3, len(keys), 1024, 3)
        labels = cm.reshape(768, len(keys), 2, 2).sum(-1)
        assert (labels == labels[:, :1]).all()
        assert (stack("constant") == records[0]["constant"][:, None]).all()
        paired[f"gate_{model}_constant"] = records[0]["constant"]
        values = {"ssdc": np.array([[float(d["ssdc"]) for d in records]])}
        for i, measure in enumerate(MEASURES):
            values[measure] = avg(probes.mean(0)[:, :, i].T / 1.96)
        values["neg_row_mae"] = -100 * avg(stack("error")[:, :, 0])
        constant = -100 * avg(records[0]["constant"][:, 0])
        values["top1"] = 100 * avg(correct)
        counts = (weights(768) @ cm.reshape(768, -1)).reshape(-1, len(keys), 4)
        values["miou"] = np.stack([iou(x) for x in counts.transpose(1, 0, 2)], axis=1)
        for metric, data in values.items():
            scores = dict(zip(keys, data.T))
            for label, stem in [("scrambled", "scramble"), ("permuted_frame", "frame")]:
                scores[label] = np.mean(
                    [scores[f"{stem}_{j}"] for j in range(3)], axis=0
                )
            if metric == "neg_row_mae":
                scores["constant"] = constant
            meta = {"model": model, "metric": metric}
            for key, score in scores.items():
                report_effect(arms, dict(**meta, arm=key), score)
            for a, b in contrasts + (
                [("clean", "constant")] if "constant" in scores else []
            ):
                report_effect(
                    effects,
                    dict(**meta, contrast=f"{a}_minus_{b}"),
                    scores[a] - scores[b],
                )
            marginal = contributions([scores[k] for k in factorial])
            for k, value in zip(("c", "z", "m"), marginal):
                report_effect(effects, dict(**meta, contrast="shapley_" + k), value)
    save("gate_arms", arms)
    save("gate_effects", effects)


def bias_terms(root):
    # Same head order as recovery_common.TOP and the six-head RB-7 study.
    blocks = {
        "small": {6: [0], 7: [2, 4, 3], 8: [4], 9: [3]},
        "base": {6: [6, 1, 2], 7: [2], 8: [10, 11]},
    }
    rows = []
    y = np.arange(14)
    for model, layers in blocks.items():
        kernels = load(root / "offset" / model / "kernels.json")
        for block, heads in layers.items():
            record = kernels[str(block)]
            assert record["max_error"] < 1e-4 and len(record["kernel"]) == len(heads)
            for head, values in zip(heads, record["kernel"]):
                kernel = np.asarray(values)
                assert len(kernel) == 27 and abs(kernel[13]) < 1e-4
                grid = np.logaddexp.reduce(kernel[y[:, None] - y + 13], axis=1)
                grid -= grid.mean()
                for term, indices, array in [
                    ("offset", range(-13, 14), kernel),
                    ("frame", range(14), grid),
                ]:
                    for i, value in zip(indices, array):
                        rows.append(
                            {
                                "model": model,
                                "block": block,
                                "head": head,
                                "term": term,
                                "index": i,
                                "logit": round(float(value), 10),
                            }
                        )
    save("bias_terms", rows)


def scale_bias(root, paired):
    arms, effects = [], []
    for model in MODELS:
        folder = root / "scale_bias" / model
        verify(load(folder / "sources.json"))
        references = {}
        truth = paired[f"gate_{model}_clean_cm"].reshape(768, 2, 2).sum(2)
        for size in (224, 320, 448):
            scores = {}
            if size > 224:
                checks = load(folder / str(size) / "endpoints.json")
                assert max(v for head in checks.values() for v in head.values()) < 1e-4
            for key in ("clean", "none", "m", "cz", "fixed", "scaled", "mirror"):
                if size == 224:
                    k = "fixed" if key == "scaled" else key
                    cm = paired[f"gate_{model}_{k}_cm"]
                else:
                    with np.load(folder / str(size) / (key + ".npz")) as f:
                        cm = f["cm"]
                    paired[f"scale_{model}_{size}_{key}"] = cm
                np.testing.assert_array_equal(truth, cm.reshape(768, 2, 2).sum(2))
                scores[key] = iou(weights(768) @ cm)
                summarize(arms, {"model": model, "size": size, "arm": key}, scores[key])
            for a, b in [
                ("fixed", "none"),
                ("fixed", "m"),
                ("fixed", "scaled"),
                ("fixed", "mirror"),
                ("m", "cz"),
            ]:
                key = a + "_minus_" + b
                val = scores[a] - scores[b]
                meta = {"model": model, "size": size, "contrast": key}
                summarize(effects, {**meta, "comparison": "level"}, val)
                if size == 224:
                    references[key] = val
                else:
                    summarize(
                        effects,
                        {**meta, "comparison": "change_from_224"},
                        val - references[key],
                    )
    save("scale_arms", arms)
    save("scale_effects", effects)


def intact_bias(root, paired):
    arms, effects = [], []
    for model in MODELS:
        folder = root / "intact_bias" / model
        verify(load(folder / "sources.json"))
        for size in (224, 320, 448):
            for window in WINDOWS:
                d = folder / str(size) / window
                check = load(d / "endpoints.json")
                assert check["identity"] < 1e-4
                assert (check["max_correction"] < 1e-4) == (size == 224)
                scores = {}
                ref = f"distance_{model}_{window}_clean"
                truth = paired[ref + "_cm"].reshape(768, 2, 2).sum(2)
                for arm in ("clean", "rescaled", "reverse"):
                    with np.load(d / (arm + ".npz")) as record:
                        cm, correct = record["cm"], record["correct"]
                    np.testing.assert_array_equal(truth, cm.reshape(768, 2, 2).sum(2))
                    assert correct.shape == (1024,) and np.isin(correct, [0, 1]).all()
                    for key, data in (("cm", cm), ("correct", correct)):
                        if size == 224 and arm == "clean":
                            np.testing.assert_array_equal(data, paired[f"{ref}_{key}"])
                        paired[f"intactbias_{model}_{size}_{window}_{arm}_{key}"] = data
                    scores[arm] = {
                        "miou": iou(weights(768) @ cm),
                        "top1": 100 * avg(correct),
                    }
                for metric in ("miou", "top1"):
                    meta = {
                        "model": model,
                        "size": size,
                        "window": window,
                        "metric": metric,
                    }
                    for arm, values in scores.items():
                        summarize(arms, {**meta, "arm": arm}, values[metric])
                    for a, b in [
                        ("rescaled", "clean"),
                        ("reverse", "clean"),
                        ("rescaled", "reverse"),
                    ]:
                        summarize(
                            effects,
                            {**meta, "contrast": f"{a}_minus_{b}"},
                            scores[a][metric] - scores[b][metric],
                        )
    save("intact_arms", arms)
    save("intact_effects", effects)


if __name__ == "__main__":
    root = Path("results")
    paired = {}
    bias_terms(root)
    for stage, function in (
        ("coords", positions),
        ("localize", localization),
        ("distance", distance),
        ("offset", offset),
        ("gate", gate),
        ("scale_bias", scale_bias),
        ("intact_bias", intact_bias),
    ):
        assert (root / (stage + ".exit")).read_text().strip() == "0"
        function(root, paired)
    np.savez_compressed("followup_pairs.npz", **paired)
