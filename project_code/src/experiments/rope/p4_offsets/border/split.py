"""Post hoc decomposition of the two directions of prefix attention and its denominator."""

import sys
from contextlib import ExitStack, contextmanager
from functools import partial
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from ..attention import _rotate, lookup, qkv
from ..protocol import SEED
from ..run import checkpoint, save_json
from ..spatial import features, load
from .placement import cache, images, predict
from .probe import HERE, OLD, arrays, main, manifest, tables

ARMS = ("off", "czr", "c", "z", "r", "cz", "cr", "zr")


def mix(q, k, v, r, bias, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    uq, uk = q[:, :, 1:], k[:, :, 1:]
    rq, rk = _rotate(q, r)[:, :, 1:], _rotate(k, r)[:, :, 1:]
    factor = q.shape[-1] ** -0.5
    content = (uq * factor) @ uk.transpose(-1, -2)
    c = ((rq if "c" in arm else uq) * factor) @ k[:, :, :1].transpose(-1, -2)
    logits = (rq * factor) @ rk.transpose(-1, -2) if "z" in arm else content
    gate = torch.sigmoid(c - logits.logsumexp(-1, keepdim=True))
    choice = (content + bias).softmax(-1) @ v[:, :, 1:]
    keys = torch.cat((k[:, :, :1], rk if "r" in arm else uk), 2)
    prefix = F.scaled_dot_product_attention(q[:, :, :1], keys, v)
    return torch.cat((prefix, torch.lerp(choice, v[:, :, :1], gate)), 2)


def forward(a, x, rope=None, attn_mask=None, is_causal=False, *, bias, arm, **kwargs):
    if rope is None or attn_mask is not None or is_causal or kwargs:
        raise RuntimeError("Unexpected input")
    out = mix(*qkv(a, x), rope, bias, arm)
    return a.proj_drop(a.proj(a.norm(out.transpose(1, 2).flatten(2))))


@contextmanager
def prefix_terms(m, fixed, arm):
    with ExitStack() as stack:
        for i, block in enumerate(m.blocks):
            a = block.attn
            stack.enter_context(
                patch.object(
                    a,
                    "forward",
                    partial(forward, a, bias=lookup(fixed[i], "both"), arm=arm),
                )
            )
        yield


@torch.no_grad()
def run(name, work, output):
    sys.path.insert(0, str(OLD))
    import coords
    import dense
    import pets

    ref = HERE / "references" / name
    parent = output / name
    folder = parent / "split"
    if not (parent / "native/complete.json").exists():
        raise RuntimeError("Incomplete movement run")
    head_file = (
        parent / "intact_fit/readout.npz" if name == "reg1_gap" else ref / "readout.npz"
    )
    pets.manifest = work / "results/frame_data.json"
    pets.out = work / "inputs/frame.zip"
    manifest(
        folder,
        ref,
        "exploratory",
        [HERE / f for f in ("DIAGNOSTIC.md", "split.py", "placement.py", "probe.py")]
        + [head_file, pets.manifest, OLD / "coords.py", OLD / "dense.py"],
    )
    m, data, train = load(work / "inputs", name)
    del train
    head = arrays(head_file)
    weights = arrays(ref / "probe_weights.npz")
    fixed = tables(ref)
    inputs = [
        images(t, 0) for x, _ in dense.dataset(m, "test", 224) for t in x.split(32)
    ]

    def measure(arm):
        with prefix_terms(m, fixed, arm):
            n = coords.score(features(m, data, SEED), weights)
            z, r = cache(m, inputs)
            pred = predict(m, z, 6, r, (head["w"], head["b"]))
        return {"counts": n, "pred": pred}

    summary = {}
    for arm in ARMS:
        row = checkpoint(folder, arm, lambda arm=arm: measure(arm))
        n = row["counts"]
        y = row["pred"]
        if n.shape != (1000, 3) or y.shape != (768, 2, 3, 2):
            raise RuntimeError("Incomplete")
        if arm in ("off", "czr"):
            k = "tables" if arm == "off" else "intact_both"
            with np.load(parent / "probe" / (k + ".npz")) as baseline:
                delta = (
                    100
                    * np.abs(n.astype(int) - baseline["counts"].astype(int)).mean(0)
                    / 196
                )
                if np.max(delta) > 0.02:
                    raise RuntimeError(f"Endpoint disagreement {delta}")
            if arm == "off":
                with np.load(parent / "tables/y_clean.npz") as clean:
                    np.testing.assert_allclose(y, clean["pred"], atol=1e-4, rtol=0)
        summary[arm] = np.r_[
            100 * n.mean(0) / 196, 700 * (y[:, 1, :2, 0] - y[:, 0, :2, 0]).mean(0)
        ].tolist()
        print(name, arm, np.round(summary[arm], 4), flush=True)
    save_json(folder / "summary.json", summary)


if __name__ == "__main__":
    main(run)
