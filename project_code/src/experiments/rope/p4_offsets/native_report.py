"""Compact, image-paired replay for the PR 12 four-patch placement test."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

MODELS = ("naver", "small", "reg1_gap")
ARMS = ("intact", "sham", "row", "col", "off", "from_6", "tables", "table_row", "table_col")


def pack(source, dest):
    """Keep only predicted coordinates. Validate identical placement order and displacement."""
    records, raw = {}, {}
    ref = None
    for model in MODELS:
        folder = source / model
        records[model] = json.loads((folder / "manifest.json").read_text())
        for name in ARMS:
            with np.load(folder / (name + ".npz"), allow_pickle=False) as z:
                if ref is None:
                    ref = z["target"], z["rows"]
                    assert len(np.unique(ref[1])) == 1000
                    np.testing.assert_allclose(ref[0][:, 1, 0] - ref[0][:, 0, 0], 4/14)
                    np.testing.assert_allclose(ref[0][:, 3, 1] - ref[0][:, 2, 1], 4/14)
                np.testing.assert_array_equal(z["target"], ref[0])
                np.testing.assert_array_equal(z["rows"], ref[1])
                raw[model + "_" + name] = z["prediction"]
    for row in compute(raw):
        saved = json.loads((source / row["model"] / "summary.json").read_text())
        suffix = row["readout"] + "_" + row["axis"]
        for arm in ARMS:
            np.testing.assert_allclose(row[arm], saved["metrics"][arm]["tracking_" + suffix][0],
                                       atol=1e-4)
        for stem in ("", "table_"):
            pair = saved["paired"][stem + suffix]
            for key in ("cost", "extra"):
                np.testing.assert_allclose(pair[key], [row[stem + key], row[stem + key + "_se"]],
                                           atol=1e-4)
            assert pair["passes"] == row[stem + "passes"]
    dest.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(dest / "positions.npz", **raw)
    (dest / "placement.json").write_bytes((json.dumps(records, indent=2) + "\n").encode())


def compute(raw):
    for model in MODELS:
        for r, readout in enumerate(("pooled", "prefix")):
            for a, axis in enumerate("yx"):
                moves = {}
                for arm in ARMS:
                    z = raw[model + "_" + arm]
                    if z.shape != (1000, 4, 2, 2) or not np.isfinite(z).all():
                        raise ValueError("Invalid paired predictions")
                    moves[arm] = 100 * (z[:, 2*a+1, r, a] - z[:, 2*a, r, a]) / (4/14)
                row = dict(model=model, readout=readout, axis=axis)
                row.update({k: float(v.mean()) for k, v in moves.items()})
                row["usable"] = bool(row["intact"] >= 25 and
                                     row["intact"] > 3 * moves["intact"].std(ddof=1) / np.sqrt(1000))
                for stem, base in (("", "intact"), ("table_", "tables")):
                    same = moves[stem + ("row", "col")[a]]
                    other = moves[stem + ("col", "row")[a]]
                    passed = row["usable"]
                    for key, delta in (("cost", moves[base] - same), ("extra", other - same)):
                        row[stem + key] = float(delta.mean())
                        se = float(delta.std(ddof=1) / np.sqrt(1000))
                        row[stem + key + "_se"] = se
                        passed = passed and row[stem + key] > 3 * se
                    row[stem + "passes"] = passed
                yield row


def replay(inputs, dest):
    with np.load(inputs, allow_pickle=False) as z:
        rows = list(compute(dict(z)))
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--pack", action="store_true")
    args = p.parse_args()
    if args.pack:
        pack(args.inputs, args.dest)
        replay(args.dest / "positions.npz", args.dest / "placement.csv")
    else:
        replay(args.inputs, args.dest)
