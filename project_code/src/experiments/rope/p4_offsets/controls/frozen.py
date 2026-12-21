"""Repeat the original frozen Pets comparison on the identical test split. No refits."""

import argparse
import sys
from pathlib import Path

import numpy as np
import timm
import torch
from safetensors.torch import load_file

from ..attention import BASELINES, EDITS, EXTENDED, MODELS, intervention
from ..environment import inspect
from ..run import checkpoint, lock_run, save_json
from ..spatial import WEIGHTS, sha

PETS_SHA = "fb87a947a3af6521c80b5fb52576863cb9735664cb006a05d81c8f159d0082fb"


@torch.no_grad()
def run(name, work, spatial, output):
    here = Path(__file__).resolve().parent
    src = here.parent
    old = src.parent / "routing_recovery"
    sys.path.insert(0, str(old))
    try:
        import dense
    finally:
        sys.path.pop(0)
    status = inspect()
    if status["mismatches"]:
        raise RuntimeError(status)
    dense.pets.out = work / "inputs/onset_pets.zip"
    dense.pets.manifest = work / "results/onset_pets.json"
    file, expected = WEIGHTS[name]
    if sha(work / "inputs" / file) != expected or sha(dense.pets.out) != PETS_SHA:
        raise ValueError("Unexpected model or Pet data")
    m = timm.create_model(MODELS[name], pretrained=False, dynamic_img_size=True)
    m.load_state_dict(load_file(work / "inputs" / file), strict=True)
    m = m.eval().cuda()
    head = here / (name + ".npz")
    folder = output / name
    spatial = spatial / name
    paths = [
        Path(__file__),
        head,
        src / "attention.py",
        old / "dense.py",
        dense.pets.manifest,
        spatial / "manifest.json",
        spatial / "tables.npz",
        spatial / "tables_intact.npz",
    ]
    lock_run(
        folder,
        {
            "name": name,
            "env": status["loaded"],
            "inputs": [expected, PETS_SHA],
            "hashes": {str(i) + "_" + p.name: sha(p) for i, p in enumerate(paths)},
        },
    )

    def tables(stem):
        with np.load(spatial / (stem + ".npz")) as f:
            return {int(k): torch.from_numpy(f[k]) for k in f.files}

    normal = tables("tables_intact")
    recovery = tables("tables")
    with np.load(head) as f:
        w, b = [torch.from_numpy(f[k]).cuda() for k in ("w", "b")]
    batches = list(dense.dataset(m, "test", 224))

    def predict(arm):
        cm = []

        def capture(module, args):
            cm.append(dense.counts(args[0][:, 1:], w, b, truth).sum(1).cpu())

        lookup = normal if arm == "intact_both" else recovery
        with (
            intervention(m, name, arm, lookup),
            m.blocks[11].attn.register_forward_pre_hook(capture),
        ):
            for x, truth in batches:
                m(x.cuda())
        counts = torch.cat(cm).numpy()
        if counts.shape != (3669, 4) or np.any(counts.sum(1) > 224**2):
            raise ValueError("Unexpected segmentation outputs")
        return {"cm": counts.astype("uint16")}

    results = {}
    for arm in (*BASELINES, *EDITS, *EXTENDED):
        cm = checkpoint(folder, arm, lambda arm=arm: predict(arm))["cm"]
        results[arm] = float(dense.score(cm[:, None]))
        print(name, arm, round(results[arm], 4), flush=True)
    save_json(folder / "frozen.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("work", "spatial", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    args = parser.parse_args()
    for model in ("naver", "small"):
        run(model, **vars(args))
