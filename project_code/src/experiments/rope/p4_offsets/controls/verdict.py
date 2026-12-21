"""Combine the three independent W8 classification decisions only when all are available."""

import argparse
import json
from pathlib import Path

import numpy as np

from ..protocol import read_references, reading


def verdict(root, rb0):
    rows = {}
    for name in ("naver", "small", "reg1_gap"):
        folder = root / name
        refs, _ = read_references(rb0, name)
        manifest = json.loads((folder / "manifest.json").read_text())
        if "ILSVRC/imagenet-1k" not in manifest:
            raise ValueError("Official stream required")
        ssdc = json.loads((rb0 / f"w8_partA_{name}.json").read_text())["conditions"]
        flags = {}
        for k in (*refs, "none", "both", "scrambled", "flipped", "symmetric"):
            with np.load(folder / (k + ".npz")) as data:
                x = data["hits"]
                if x.shape != (5000,) or not np.isin(x, [0, 1]).all():
                    raise ValueError("Expected 5,000 per-image correctness indicators")
                if k in refs:
                    anchor = ssdc["Cref" if k == "window" else k]["ssdc"][11]
                    np.testing.assert_allclose(
                        data["batch"], anchor, atol=1e-3, rtol=0, equal_nan=False
                    )
                    if abs(int(x.sum()) - int(refs[k].sum())) > 5:
                        raise ValueError(f"{name} {k} outside top-1 tolerance")
                flags[k] = x
        rows[name] = reading(flags)
    return {
        "all_three_pass": all(r["decision"] == "passes" for r in rows.values()),
        "models": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("rb0", type=Path)
    args = parser.parse_args()
    print(json.dumps(verdict(args.root, args.rb0), indent=2, allow_nan=False))
