"""Replay the independent 224px measurements from paired outputs on CPU."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ARMS = (
    "baseline",
    "floor",
    "window",
    "none",
    "row",
    "col",
    "both",
    "scrambled",
    "flipped",
    "symmetric",
    "late_none",
    "late_both",
    "intact_both",
)
MODELS = ("naver", "small", "reg1_gap")
PROBES = ("exact", "row", "column")
CONTRASTS = (
    ("window", "floor"),
    ("window", "none"),
    ("both", "none"),
    ("window", "both"),
    ("both", "scrambled"),
    ("both", "flipped"),
    ("both", "symmetric"),
    ("late_both", "late_none"),
    ("window", "late_both"),
    ("intact_both", "baseline"),
)


def miou(cm):
    tn, fp, fn, tp = np.moveaxis(cm.astype(np.float64), -1, 0)
    return 50 * (tn / (tn + fp + fn) + tp / (tp + fp + fn))


def export(raw, destination):
    data = {}
    for name in MODELS:
        folder = raw / "spatial" / name
        summary = json.loads((folder / "spatial.json").read_text())
        scores = []
        counts = []
        pet = []
        for arm in ARMS:
            with np.load(folder / (arm + ".npz")) as row:
                scores.append([float(row["image"]), float(row["batch"])])
            with np.load(folder / ("probe_" + arm + ".npz")) as probes:
                n = probes["counts"]
                assert n.shape == (1000, 3) and n.max() <= 196
                counts.append(n)
            np.testing.assert_allclose(
                [*scores[-1], *(100 * n.mean(0) / 196)],
                [summary[arm][key] for key in ("image", "batch", *PROBES)],
                rtol=0,
                atol=1e-10,
            )
            if name != "reg1_gap":
                root = raw / "petcheck" / name
                with np.load(root / (arm + ".npz")) as masked:
                    cm = masked["cm"]
                    assert cm.shape == (3669, 4)
                    if pet:
                        np.testing.assert_array_equal(cm.sum(1), pet[0].sum(1))
                    pet.append(cm)
                np.testing.assert_allclose(
                    miou(cm.sum(0)),
                    json.loads((root / "frozen.json").read_text())[arm],
                    rtol=0,
                    atol=1e-8,
                )
        data[name + "_ssdc"] = np.stack(scores)
        data[name + "_probe"] = np.stack(counts, 1)
        if pet:
            data[name + "_pet"] = np.stack(pet, 1)
    np.savez_compressed(destination, arms=ARMS, **data)


def bootstrap(values, stat):
    n = len(values)
    rng = np.random.default_rng(4132)
    flat = values.reshape(n, -1).astype(float)
    boot = []
    for _ in range(40):
        w = rng.multinomial(n, np.full(n, 1 / n), size=100)
        boot.append(stat(((w @ flat) / n).reshape((100, *values.shape[1:]))))
    return np.concatenate([stat(values.mean(0, keepdims=True)), *boot])


def write(path, rows):
    with path.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def build(folder):
    table, effects = [], []
    with np.load(folder / "measurements.npz") as raw:
        assert tuple(raw["arms"]) == ARMS
        for name in MODELS:
            probes = bootstrap(raw[name + "_probe"], lambda a: a * 100 / 196)
            stats = {key: probes[:, :, j] for j, key in enumerate(PROBES)}
            if name + "_pet" in raw:
                stats["pet_miou"] = bootstrap(raw[name + "_pet"], miou)
            for i, arm in enumerate(ARMS):
                img, batch = raw[name + "_ssdc"][i]
                row = {
                    "model": name,
                    "arm": arm,
                    "ssdc_image": round(float(img), 8),
                    "ssdc_batch": round(float(batch), 8),
                }
                row.update({k: round(float(v[0, i]), 7) for k, v in stats.items()})
                row.setdefault("pet_miou", "")
                table.append(row)
            for key, v in stats.items():
                for a, b in CONTRASTS:
                    delta = v[:, ARMS.index(a)] - v[:, ARMS.index(b)]
                    lo, hi = np.percentile(delta[1:], [2.5, 97.5])
                    effects.append(
                        {
                            "model": name,
                            "metric": key,
                            "a": a,
                            "b": b,
                            "delta": round(float(delta[0]), 7),
                            "low": round(float(lo), 7),
                            "high": round(float(hi), 7),
                        }
                    )
    write(folder / "scores.csv", table)
    write(folder / "effects.csv", effects)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--raw", type=Path)
    args = parser.parse_args()
    if args.raw:
        args.folder.mkdir(exist_ok=True, parents=True)
        export(args.raw, args.folder / "measurements.npz")
    build(args.folder)
