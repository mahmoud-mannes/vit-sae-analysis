"""CPU replay of the official top-1 runs, including the held-out groups."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ..protocol import (
    DRAWS,
    groups,
    join_folds,
    read_references,
    split_folds,
    summarize,
)
from .report import ARMS, MODELS
from .verdict import verdict

GROUPS = ("ranked", *(f"random{i}" for i in range(DRAWS)))
NAMES = ARMS + tuple(f"{g}_{arm}" for g in GROUPS for arm in ("none", "both"))


def save_json(path, obj):
    path.write_text(
        json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )


def read_hits(path, n):
    with np.load(path, allow_pickle=False) as data:
        x = data["hits"]
    if x.shape != (n,) or not np.isin(x, [0, 1]).all():
        raise ValueError(f"Invalid correctness vector in {path.name}")
    return x.astype(np.int8)


def collect(folder, rb0, name):
    anchors, singles = read_references(rb0, name)
    fold = split_folds(5000)
    selection = json.loads((folder / "selection.json").read_text())
    np.testing.assert_array_equal(selection["held_out_fold"], fold)
    plans = [groups(anchors["window"], singles, fold, h) for h in range(2)]
    if json.loads(json.dumps(plans)) != selection["heads_by_held_out_fold"]:
        raise ValueError("Selected groups changed")
    vectors = [read_hits(folder / (arm + ".npz"), 5000) for arm in ARMS]
    for label in GROUPS:
        for arm in ("none", "both"):
            parts = [
                read_hits(folder / f"{label}_{arm}_{held}.npz", 2500)
                for held in range(2)
            ]
            vectors.append(join_folds(fold, parts))
    return np.stack(vectors)


def export(raw, rb0, folder):
    decision = verdict(raw, rb0)
    data = {"held_out_fold": split_folds(5000)}
    for name in MODELS:
        model = raw / name
        manifest = json.loads((model / "manifest.json").read_text())
        if (
            manifest.get("model") != name
            or manifest.get("validation", {}).get("source") != "ILSVRC/imagenet-1k"
        ):
            raise ValueError("Expected pinned W8 validation slice")
        table = collect(model, rb0, name)
        result = json.loads((model / "summary.json").read_text())
        if result["decision_6_8"] != decision["models"][name]:
            raise ValueError("Inconsistent decision")
        for k, x in zip(NAMES, table):
            np.testing.assert_allclose(
                x.mean() * 100, result["top1_pct"][k], atol=1e-10, rtol=0
            )
        data[name] = table
        target = folder / name
        target.mkdir(exist_ok=True, parents=True)
        # The fold vector is shared across all models. Keep it once in top1.npz.
        plans = json.loads((model / "selection.json").read_text())[
            "heads_by_held_out_fold"
        ]
        (target / "selection.json").write_bytes(
            (
                "[\n"
                + ",\n".join(json.dumps(plan, sort_keys=True) for plan in plans)
                + "\n]\n"
            ).encode()
        )
        for k in ("manifest", "anchors", "summary"):
            (target / (k + ".json")).write_bytes((model / (k + ".json")).read_bytes())
    np.savez_compressed(folder / "top1.npz", arms=NAMES, **data)
    save_json(folder / "verdict.json", decision)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def replay(folder):
    points = []
    effects = []
    comparisons = []
    decisions = {}
    with np.load(folder / "top1.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["held_out_fold"], split_folds(5000))
        if tuple(data["arms"]) != NAMES:
            raise ValueError("Expected all conditions in the published order")
        for name in MODELS:
            table = data[name]
            if table.shape != (len(NAMES), 5000) or not np.isin(table, [0, 1]).all():
                raise ValueError("Invalid top-1 matrix")
            scores = dict(zip(NAMES, table))
            summary = summarize(scores)
            original = json.loads((folder / name / "summary.json").read_text())
            for key, values in summary["paired_points"].items():
                for stat, value in values.items():
                    np.testing.assert_allclose(
                        value, original["paired_points"][key][stat], atol=1e-7, rtol=0
                    )
                effects.append(
                    {
                        "model": name,
                        "contrast": key,
                        **{k: round(v, 6) for k, v in values.items()},
                    }
                )
            decisions[name] = summary["decision_6_8"]
            for key, v in scores.items():
                points.append(
                    {
                        "model": name,
                        "arm": key,
                        "hits": int(v.sum()),
                        "top1_pct": round(float(v.mean() * 100), 4),
                    }
                )
            for key, v in decisions[name]["both_minus"].items():
                diff = scores["both"].astype(int) - scores[key]
                comparisons.append(
                    {
                        "model": name,
                        "control": key,
                        "wins": int((diff == 1).sum()),
                        "losses": int((diff == -1).sum()),
                        "gain_pp": round(v["gain_pp"], 6),
                        "paired_se_pp": round(v["paired_se_pp"], 6),
                        "above_3se": v["above_3se"],
                    }
                )
    joint = {
        "models": decisions,
        "all_three_pass": all(v["decision"] == "passes" for v in decisions.values()),
    }
    expected = json.loads((folder / "verdict.json").read_text())
    if joint["all_three_pass"] != expected["all_three_pass"]:
        raise ValueError("Inconsistent joint decision")
    for name, d in decisions.items():
        ref = expected["models"][name]
        if d["decision"] != ref["decision"] or d["fraction"] != ref["fraction"]:
            raise ValueError("Inconsistent model decision")
        for k, v in d["both_minus"].items():
            for key, x in v.items():
                np.testing.assert_allclose(
                    x, ref["both_minus"][k][key], rtol=0, atol=1e-10
                )
    write_csv(folder / "top1.csv", points)
    write_csv(folder / "contrasts.csv", effects)
    write_csv(folder / "controls.csv", comparisons)
    return joint


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--rb0", type=Path)
    args = parser.parse_args()
    if args.raw:
        if not args.rb0:
            parser.error("The raw replay also requires --rb0")
        export(args.raw, args.rb0, args.folder)
    print(json.dumps(replay(args.folder), indent=2, allow_nan=False))
