"""Export paired task measurements without images, masks, labels or model weights."""

import argparse
import json
from pathlib import Path

import numpy as np


def export(root: Path, target: Path) -> None:
    paired = {}
    for model in ("small", "base"):
        for window in ("recover", "intact"):
            for arm in ("clean", "none", "cz", "m"):
                name = f"{model}_{window}_{arm}"
                dense = root / "dense" / model / f"test_224_{window}" / f"{arm}.npz"
                with np.load(dense, allow_pickle=False) as data:
                    # Pool the four disjoint pixel regions, retaining the image axis.
                    counts = data["cm"].sum(axis=1)
                assert counts.shape == (768, 4)
                assert (counts >= 0).all() and counts.sum(axis=1).max() <= 224**2
                paired["pets_" + name] = counts.astype(np.uint16)
                path = root / "transfer" / model / window / f"{arm}.json"
                correct = np.asarray(json.loads(path.read_text())["correct"])
                assert correct.shape == (1024,) and np.isin(correct, [0, 1]).all()
                paired["imagenet_" + name] = correct.astype(np.uint8)
    np.savez_compressed(target, **paired)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("paired.npz"))
    args = parser.parse_args()
    export(args.root, args.out)
