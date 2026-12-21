"""Rebuild Phase 1 tables from raw results or the released image pairs."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from stats import band, iou, verify, weights

MODELS = ("base", "small")
ARMS = ("off", "m", "g", "r", "mg", "mr", "gr", "mgr")
SUBSETS = ("d", "a", "x", "da", "dx", "ax")
EXTRA = (*SUBSETS, "fixed_only", "mz", "cr", "c", "z")
KEYS = (
    "intact",
    *("full_" + k for k in ARMS),
    *("short_" + k for k in ARMS if k != "mgr"),
    *EXTRA,
)
FILL = ("neutral", "color")
EDGES = (
    "intact",
    "aligned",
    "centered",
    "opposed",
    "virtual",
    "mz",
    "cr",
    "off",
    "global",
)
READOUTS = ("mean", "cls")
PAIRS = Path("frame_pairs.npz")
REFIT = (
    "intact",
    "full_mgr",
    "full_off",
    "full_m",
    "full_gr",
    "full_g",
    "full_r",
    "mz",
    "cr",
    "da",
    "x",
)


def export():
    data = {}
    for name in MODELS:
        root = Path("results/frame") / name
        for folder in [root, root / "extra", root / "refit", root / "conflict"]:
            verify(json.loads((folder / "sources.json").read_text()))
        with np.load(root / "conflict/opposed.npz") as f:
            for field in f.files:
                data[f"{name}_conflict_{field}"] = f[field]
        for key in REFIT:
            with np.load(root / "refit" / (key + ".npz")) as f:
                for field in f.files:
                    data[f"{name}_refit_{key}_{field}"] = f[field]
        for key in (*KEYS, *FILL, "targets"):
            parent = root / "extra" if key in (*EXTRA, *FILL) else root
            with np.load(parent / (key + ".npz")) as f:
                for field in f.files:
                    data[f"{name}_{key}_{field}"] = f[field]
        data[name + "_constant"] = np.array(
            [
                json.loads((root / k / "fit.json").read_text())["constant"]
                for k in ("natural", "box")
            ]
        )
    np.savez_compressed(PAIRS, **data)


def write(key, rows):
    with Path(f"frame_{key}.csv").open("w", newline="", encoding="utf8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def paired(p):
    # image, minus/plus, readout, axis. Only score the moved axis.
    return np.stack([p[:, :2, :, 0], p[:, 2:, :, 1]], axis=-1).astype(float)


def calibrate(dev):
    z = paired(dev)
    mu = z.mean((0, 1))
    centered = z - mu
    truth = np.array([-2, 2])[None, :, None, None] / 14
    slope = (centered * truth).mean((0, 1)) / np.maximum(
        (centered**2).mean((0, 1)), 1e-14
    )
    return slope, 0.5 - mu * slope


def metrics(p, radius=2, fit=None):
    z = paired(p)
    if fit is not None:
        z = z * fit[0] + fit[1]
    lo, hi = z[:, 0], z[:, 1]
    truth = np.array([-radius, radius])[None, :, None, None]
    return {
        "order_pct": 100 * np.where(np.abs(hi - lo) < 1e-4, 0.5, hi > lo),
        "movement_pct": 100 * (hi - lo) * 14 / (2 * radius),
        "side_pct": 50 * ((lo < 0.5).astype(float) + (hi >= 0.5)),
        "mae_patches": np.abs((z - 0.5) * 14 - truth).mean(1),
    }


def axes(x):
    return np.concatenate([x, x.mean(-1, keepdims=True)], axis=-1)


def means(values):
    return {key: round(float(value.mean()), 7) for key, value in values.items()}


def summaries(values, labels, rows, extra=None):
    for j, readout in enumerate(READOUTS):
        for i, axis in enumerate(("row", "col", "both")):
            scores = means({k: axes(x)[:, j, i] for k, x in values.items()})
            rows.append(
                {**labels, "readout": readout, "axis": axis, **scores, **(extra or {})}
            )


def contrasts(d):
    for a, b in (
        ("full_m", "full_gr"),
        ("full_mgr", "full_gr"),
        ("full_m", "full_mgr"),
        ("short_m", "short_gr"),
        ("full_mgr", "short_gr"),
        ("full_mgr", "full_off"),
        ("mz", "full_off"),
        ("cr", "full_off"),
        ("mz", "cr"),
        ("c", "z"),
        ("da", "full_gr"),
        ("d", "full_gr"),
        ("da", "d"),
        ("full_mgr", "da"),
        ("full_mgr", "dx"),
        ("full_mgr", "ax"),
        ("x", "full_gr"),
        ("fixed_only", "full_off"),
    ):
        yield a + "_minus_" + b, d[a] - d[b]
    yield "mz_cr_interaction", d["full_mgr"] - d["mz"] - d["cr"] + d["full_off"]

    # Average the marginal contribution over all six orders of adding D, A and X.
    def lookup(code):
        key = "".join(c for c in "dax" if c in code)
        return d[{"": "full_gr", "dax": "full_mgr"}.get(key, key)]

    for term in "dax":
        others = "dax".replace(term, "")
        yield (
            "order_average_" + term,
            sum(
                (lookup(s + term) - lookup(s)) * w
                for s, w in zip(
                    ("", *others, others), (1 / 3, 1 / 6, 1 / 6, 1 / 3), strict=True
                )
            ),
        )


def effects(rows, model, metric, head, diffs):
    for key, value in diffs:
        rows.append(
            {
                "model": model,
                "metric": metric,
                "readout": head,
                "contrast": key,
                **band(value),
            }
        )


def resample(keys, values):
    return dict(
        zip(
            keys,
            (weights(len(values[0])) @ np.column_stack(values) / len(values[0])).T,
            strict=True,
        )
    )


def build():
    tiles, edges, natural, fx, seg = [], [], [], [], []
    with np.load(PAIRS) as f:
        data = {k: f[k] for k in f.files}
    for model in MODELS:

        def arr(k, field, model=model):
            return data[f"{model}_{k}_{field}"]

        fit = {key: calibrate(arr(key, "dev")) for key in KEYS}
        for split, keys in (
            ("original", ("intact", "full_mgr", "full_off")),
            ("test", KEYS),
        ):
            for cal in (False, True):
                if split == "original" and cal:
                    continue
                scores = {}
                for key in keys:
                    pred = arr(key, split)
                    assert pred.shape == (768, 4, 2, 2) and np.isfinite(pred).all()
                    if key == "full_off":
                        assert np.abs(np.diff(paired(pred), axis=1)).max() < 1e-4
                    vals = metrics(pred, fit=fit[key] if cal else None)
                    summaries(
                        vals,
                        {
                            "model": model,
                            "split": split,
                            "arm": key,
                            "calibrated": int(cal),
                        },
                        tiles,
                    )
                    scores[key] = vals
                if split == "test" and not cal:
                    for j, head in enumerate(READOUTS):
                        for metric in vals:
                            d = resample(
                                keys, [scores[k][metric][:, j].mean(-1) for k in keys]
                            )
                            effects(fx, model, metric, head, contrasts(d))
        matrices = [arr(k, "cm") for k in KEYS]
        assert all(
            np.array_equal(
                cm.reshape(-1, 2, 2).sum(2), matrices[0].reshape(-1, 2, 2).sum(2)
            )
            for cm in matrices
        )
        totals = weights(768) @ np.hstack(matrices).astype(float)
        scores = dict(zip(KEYS, map(iou, np.hsplit(totals, len(KEYS))), strict=True))
        for key, score in scores.items():
            seg.append(dict(model=model, arm=key, **band(score)))
        effects(fx, model, "miou", "dense", contrasts(scores))
        valid = arr("targets", "valid")
        truth = arr("targets", "y")[valid]
        for j, task in enumerate(("centroid", "box")):
            metrics_nat = {}
            for key in ("constant", *KEYS):
                pred = (
                    data[model + "_constant"][None, :, None, :]
                    if key == "constant"
                    else arr(key, "natural")[valid]
                )
                loss = 100 * np.abs(pred[:, j] - truth[:, j, None])
                if key == "constant":
                    loss = np.repeat(loss, 2, axis=1)
                summaries(
                    {"mae_pct": loss},
                    {"model": model, "task": task, "arm": key, "n": len(truth)},
                    natural,
                )
                metrics_nat[key] = loss
            for i, head in enumerate(READOUTS):
                d = resample(
                    metrics_nat.keys(), [x[:, i].mean(-1) for x in metrics_nat.values()]
                )
                effects(fx, model, task + "_mae_pct", head, contrasts(d))
                effects(
                    fx,
                    model,
                    task + "_mae_pct",
                    head,
                    (
                        (k + "_minus_constant", v - d["constant"])
                        for k, v in d.items()
                        if k != "constant"
                    ),
                )
        for fill in FILL:
            for radius in (1, 3):
                for cal in (False, True):
                    samples = {}
                    # Virtual-only readings are scored against the virtual location.
                    for key in EDGES:
                        v = arr(fill, f"p{radius}_{key}")
                        assert v.shape == (384, 4, 2, 2) and np.isfinite(v).all()
                        if key == "global":
                            assert (
                                np.max(np.abs(v - arr(fill, f"p{radius}_aligned")))
                                < 1e-4
                            )
                        if key == "off":
                            assert np.max(np.abs(np.diff(paired(v), axis=1))) < 1e-4
                        ref = {
                            "aligned": "full_mgr",
                            "centered": "full_mgr",
                            "opposed": "full_mgr",
                            "virtual": "full_mgr",
                            "global": "full_mgr",
                            "off": "full_off",
                        }.get(key, key)
                        vals = metrics(v, radius, fit[ref] if cal else None)
                        summaries(
                            vals,
                            {
                                "model": model,
                                "fill": fill,
                                "radius": radius,
                                "arm": key,
                                "calibrated": int(cal),
                            },
                            edges,
                        )
                        samples[key] = vals["movement_pct"]
                    if not cal:
                        for i, head in enumerate(READOUTS):
                            d = resample(
                                EDGES, [samples[k][:, i].mean(-1) for k in EDGES]
                            )
                            terms = [
                                (
                                    "aligned_minus_centered",
                                    d["aligned"] - d["centered"],
                                ),
                                ("aligned_minus_opposed", d["aligned"] - d["opposed"]),
                                ("virtual_only", d["virtual"]),
                                ("frame_only", d["centered"]),
                                (
                                    "nonadditive",
                                    d["aligned"] - d["centered"] - d["virtual"],
                                ),
                                ("relative_only", d["mz"]),
                                ("direct_only", d["cr"]),
                            ]
                            effects(
                                fx, model, f"{fill}_{radius}_movement_pct", head, terms
                            )
    refits = []
    for model in MODELS:
        for radius in (0, 1, 2, 3):
            for key in REFIT:
                v = data[f"{model}_refit_{key}_p{radius}"]
                n = 768 if radius == 2 else 384
                assert v.shape == (n, 4, 2, 2) and np.isfinite(v).all()
                if radius == 0:
                    assert np.max(np.abs(v - v[:, :1])) < 1e-4
                    vals = {"mae_patches": 14 * np.abs(v[:, 0].astype(float) - 0.5)}
                else:
                    vals = metrics(v, radius)
                labels = {"model": model, "arm": key, "radius": radius, "images": n}
                for i, head in enumerate(READOUTS):
                    for j, axis in enumerate(("row", "col", "both")):
                        for k, x in vals.items():
                            metric = axes(x)[:, i, j]
                            refits.append(
                                {
                                    **labels,
                                    "readout": head,
                                    "axis": axis,
                                    "metric": k,
                                    **band(weights(n) @ metric / n),
                                }
                            )
            if radius:
                for i, head in enumerate(READOUTS):
                    for metric in ("side_pct", "mae_patches", "movement_pct"):
                        d = resample(
                            REFIT,
                            [
                                metrics(data[f"{model}_refit_{key}_p{radius}"], radius)[
                                    metric
                                ][:, i].mean(-1)
                                for key in REFIT
                            ],
                        )
                        terms = [
                            (a + "_minus_" + b, d[a] - d[b])
                            for a, b in (
                                ("full_m", "full_gr"),
                                ("mz", "cr"),
                                ("full_mgr", "full_off"),
                                ("full_mgr", "intact"),
                                ("da", "full_gr"),
                            )
                        ]
                        effects(fx, model, f"refit_{radius}_{metric}", head, terms)
    conflict = []
    arms = ("aligned", "opposed", "query", "key")
    for model in MODELS:
        for fit_kind in ("frozen", "refit"):
            results = {
                arm: metrics(data[f"{model}_conflict_{fit_kind}_{arm}"], 3)
                for arm in arms
            }
            for j, readout in enumerate(READOUTS):
                for i, axis in enumerate(("row", "col", "both")):
                    for score in (
                        "order_pct",
                        "side_pct",
                        "mae_patches",
                        "movement_pct",
                    ):
                        obs = resample(
                            arms, [axes(results[k][score])[:, j, i] for k in arms]
                        )
                        if score == "movement_pct":
                            for arm in arms[1:]:
                                obs[arm + "_effect"] = obs[arm] - obs["aligned"]
                            obs["interaction"] = (
                                obs["opposed"]
                                + obs["aligned"]
                                - obs["query"]
                                - obs["key"]
                            )
                        for term, values in obs.items():
                            conflict.append(
                                {
                                    "model": model,
                                    "fit": fit_kind,
                                    "readout": readout,
                                    "axis": axis,
                                    "metric": score,
                                    "term": term,
                                    **band(values),
                                }
                            )
    for name, rows in (
        ("conflict", conflict),
        ("refit", refits),
        ("tiles", tiles),
        ("edge", edges),
        ("natural", natural),
        ("effects", fx),
        ("seg", seg),
    ):
        write(name, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-pairs", action="store_true")
    if not parser.parse_args().from_pairs:
        export()
    build()
