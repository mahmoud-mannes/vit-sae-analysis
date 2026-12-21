"""Compute the paired comparisons from saved measurements with NumPy only."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from stats import band, iou, verify, weights

MAIN = ("off", "m", "g", "r", "mg", "mr", "gr", "mgr")
MODELS = ("base", "small")
PAIRS = Path("window_pairs.npz")
GROUPS = Path("window_groups.json")


def labels(groups):
    yield from MAIN
    for key in ("mgr", "off", "gr", "mr", "mg"):
        yield "intact_" + key
    for group in groups:
        yield group + "_gr"
        if not group.startswith("random"):
            yield group + "_off"


def export():
    saved, groups = {}, {}
    for model in MODELS:
        root = Path("results/window") / model
        verify(json.loads((root / "sources.json").read_text()))
        groups[model] = json.loads((root / "groups.json").read_text())
        for name in ["training", *labels(groups[model])]:
            with np.load(root / (name + ".npz")) as f:
                for k in f.files:
                    saved[f"{model}_{name}_{k}"] = f[k]
        check = Path("results/window_check") / model
        verify(json.loads((check / "sources.json").read_text()))
        for length in ("short", "long"):
            for arm in MAIN:
                with np.load(check / f"{length}_{arm}.npz") as sample:
                    if length == "short":
                        np.testing.assert_array_equal(
                            sample["cm"], saved[f"{model}_{arm}_cm"]
                        )
                    else:
                        saved[f"{model}_long_{arm}_cm"] = sample["cm"]
                    saved[f"{model}_{length}_{arm}_extra"] = sample["correct"]
    np.savez_compressed(PAIRS, **saved)
    GROUPS.write_text(json.dumps(groups, indent=1) + "\n", encoding="utf-8")


def write(name, rows):
    with open("window_" + name + ".csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def compare(d, n):
    yield "total", d["mgr"] - d["off"]
    yield "m_only_minus_full", d["m"] - d["mgr"]
    yield "both_cls_only_minus_off", d["gr"] - d["off"]
    for letter, rest in (("m", "gr"), ("g", "mr"), ("r", "mg")):
        yield letter + "_alone_gain", d[letter] - d["off"]
        loss = d["mgr"] - d[rest]
        yield letter + "_removal_loss", loss
        if "intact_mgr" in d:
            ordinary = d["intact_mgr"] - d["intact_" + rest]
            yield letter + "_intact_loss", ordinary
            yield letter + "_extra_loss", loss - ordinary
    yield "mix_vs_gate_reverse_on", d["mr"] - d["gr"]
    if "intact_mgr" not in d:
        return
    for k in d:
        if k.endswith(("_off", "_gr")) and not k.startswith("intact"):
            yield "loss_" + k, d["mgr"] - d[k]
    rnd = np.mean([d[f"random{i}_gr"] for i in range(8)], axis=0)
    yield "loss_random_mean", d["mgr"] - rnd
    yield "task_minus_random_loss", rnd - d[f"task{n}_gr"]
    for size in (n // 2, n, n + n // 2):
        for suffix in ("gr", "off"):
            yield (
                f"task_minus_spatial_loss_{size}_{suffix}",
                d[f"spatial{size}_{suffix}"] - d[f"task{size}_{suffix}"],
            )


def build():
    groups = json.loads(GROUPS.read_text())
    rows, effects, train, checks = [], [], [], []
    with np.load(PAIRS) as f:
        data = {k: f[k] for k in f.files}
    for model in MODELS:
        n = 12 if model == "base" else 6
        keys = list(labels(groups[model]))

        def read(k, field, model=model):
            return data[f"{model}_{k}_{field}"]

        baseline = read("mgr", "cm").reshape(-1, 2, 2).sum(-1)
        for k in keys:
            for field in ("cm", "refit") if k in MAIN else ("cm",):
                cm = read(k, field)
                assert cm.shape == (3669, 4)
                np.testing.assert_array_equal(cm.reshape(-1, 2, 2).sum(-1), baseline)
            assert read(k, "correct").shape == (1024,)
            assert read(k, "probe").shape == (1024, 3)

        def dense(arms, field, read=read):
            totals = weights(3669) @ np.hstack([read(k, field) for k in arms]).astype(
                float
            )
            return {
                k: iou(v)
                for k, v in zip(arms, np.hsplit(totals, len(arms)), strict=True)
            }

        frozen = dense(keys, "cm")
        refit = dense(MAIN, "refit")
        accuracy = (
            weights(1024)
            @ np.stack([read(k, "correct") for k in keys], axis=1)
            * 100
            / 1024
        )
        top = dict(zip(keys, accuracy.T, strict=True))
        longs = {key: data[f"{model}_long_{key}_cm"] for key in MAIN}
        for counts in longs.values():
            np.testing.assert_array_equal(counts.reshape(-1, 2, 2).sum(-1), baseline)
        np.testing.assert_array_equal(longs["mgr"], read("mgr", "cm"))
        np.testing.assert_array_equal(
            read("short_mgr", "extra"), read("long_mgr", "extra")
        )
        long_scores = dense(MAIN, "cm", lambda key, field, longs=longs: longs[key])
        for length, d in (("short", frozen), ("long", long_scores)):
            test = np.stack([read(f"{length}_{key}", "extra") for key in MAIN], axis=1)
            assert test.shape == (4096, 8)
            # Byte audit found repack row 16351 also at 13857 in the earlier
            # gate study. Keep all planned rows in the primary measurement.
            dedup = np.delete(test, 16351 - 16000, axis=0).mean(0) * 100
            extra = dict(zip(MAIN, (weights(4096) @ test * 100 / 4096).T, strict=True))
            for key in MAIN:
                checks.append(
                    {
                        "model": model,
                        "last_block": 8 if length == "short" else 11,
                        "condition": key,
                        "miou": round(d[key][0], 7),
                        "top1_4096": extra[key][0],
                        "top1_4095": round(dedup[MAIN.index(key)], 8),
                    }
                )
            for label, delta in compare(extra, n):
                effects.append(
                    dict(
                        model=model,
                        metric=length + "_top1_4096",
                        comparison=label,
                        **band(delta),
                    )
                )
        for label, delta in compare(long_scores, n):
            effects.append(
                dict(model=model, metric="long_miou", comparison=label, **band(delta))
            )
        for k in keys:
            exact, row, col = read(k, "probe").mean(0) / 1.96
            rows.append(
                {
                    "model": model,
                    "condition": k,
                    "miou": round(frozen[k][0], 7),
                    "refit": round(refit[k][0], 7) if k in refit else "",
                    "top1": top[k][0],
                    "ssdc_rb0": round(float(read(k, "rb0")), 8),
                    "ssdc_independent": round(float(read(k, "ssdc")), 8),
                    "exact": round(exact, 6),
                    "row": round(row, 6),
                    "column": round(col, 6),
                }
            )
        for field, d in (("miou", frozen), ("refit", refit), ("top1", top)):
            for label, delta in compare(d, n):
                effects.append(
                    dict(model=model, metric=field, comparison=label, **band(delta))
                )
        pairs = [(b, h) for b in (6, 7, 8) for h in range(n)]

        def training(k, read=read):
            return float(
                iou(read("training", k).astype(float).sum(0, keepdims=True))[0]
            )

        costs = {
            (b, h): training("reference") - training(f"b{b}h{h}") for b, h in pairs
        }
        for rank, (b, h) in enumerate(
            sorted(pairs, key=lambda x, costs=costs: -costs[x]), 1
        ):
            if rank <= n + n // 2:
                assert groups[model][f"task{n + n // 2}"][rank - 1] == [b, h]
            train.append(
                {
                    "model": model,
                    "rank": rank,
                    "block": b,
                    "head": h,
                    "training_miou_loss": round(costs[b, h], 7),
                }
            )
    write("scores", rows)
    write("effects", effects)
    write("ranking", train)
    write("check", checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-pairs", action="store_true")
    if not parser.parse_args().from_pairs:
        export()
    build()
