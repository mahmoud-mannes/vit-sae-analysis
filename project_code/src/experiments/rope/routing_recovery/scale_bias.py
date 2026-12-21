"""Transfer a 224-pixel relative term to 320 and 448, with no new fits."""

import json
import time
from contextlib import contextmanager
from functools import partial
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from timm.layers import apply_rot_embed_cat as rotate

import dense
import distance
import gate
import gate_data
import intervene
import offset
import pets
from recovery_common import ROOT, TOP, check, model, provenance, save, setup, sha
from coords import load_state

ARMS = ("clean", "none", "m", "cz", "fixed", "scaled", "mirror")
OUT = ROOT / "scale_bias"


def tables(prior, training, side):
    """Reduce to one number per signed displacement and compare shared entries."""
    idx = torch.arange(side**2, device=prior.device) // side
    lookup = idx[:, None] - idx + side - 1
    square = prior[:, :, ::side, ::side]
    kernel = torch.stack(
        [square.diagonal(-d, -2, -1).mean(-1) for d in range(1 - side, side)], -1
    )
    bias = kernel[..., lookup]
    shared = kernel[..., side - 14 : side + 13]
    err = {
        "signed": float((prior - bias).abs().max()),
        "shared": float((shared - training).abs().max()),
    }
    assert max(err.values()) < 1e-4, err
    scaled = F.interpolate(
        training, size=2 * side - 1, mode="linear", align_corners=True
    )
    return {
        "fixed": bias,
        "scaled": scaled[..., lookup],
        "mirror": bias.transpose(-1, -2),
    }, err


def mix(a, q0, k0, v, r, axis, step, mode, permutation, *, fields):
    """Use disabled C and Z for every bias. Only patch choice varies."""
    assert axis == "row"
    _, active = intervene.parameters(r, axis, 1)
    q = torch.where(active, q0[:, :, 1:], rotate(q0[:, :, 1:], r)) * a.scale
    k = torch.where(active, k0[:, :, 1:], rotate(k0[:, :, 1:], r))
    p = q @ k.transpose(-1, -2)
    c = q @ k0[:, :, :1].transpose(-1, -2)
    alpha = (c - p.logsumexp(-1, keepdim=True)).sigmoid()
    values = (p + fields[id(a)][mode]).softmax(-1) @ v[:, :, 1:]
    return values + alpha * (v[:, :, :1] - values), None


@contextmanager
def intervene_at_size(m, group, fields, key):
    if key in gate.FACTORIAL:
        with gate.intervention(m, group, fields, key):
            yield
    else:
        fn = partial(mix, fields=fields)
        with patch.object(intervene, "components", fn), intervene.edit(m, group, key):
            yield


@torch.no_grad()
def run(name):
    base = ROOT / "offset" / name
    head = ROOT / "distance" / name / "head.npz"
    files = [base / "kernels.json", base / "means.npz", head, gate_data.MANIFEST]
    sources = distance.SOURCE + [
        "gate.py",
        "gate_data.py",
        "offset.py",
        "scale_bias.py",
        "SCALE.md",
    ]
    src = provenance(sources + list(map(str, files)))
    path = OUT / name / "sources.json"
    if path.exists():
        assert json.loads(path.read_text()) == src
    save(path, src)
    m, _ = model(name)
    means, seg = load_state(base / "means.npz"), load_state(head)
    training = json.loads((base / "kernels.json").read_text())
    for size in (320, 448):
        check()
        side = size // 16
        folder = OUT / name / str(size)
        batches = list(dense.dataset(m, "gate", size))
        cache = distance.natural_cache(m, batches, "recover")
        r = cache[0][1]
        fields, errors = {}, {}
        for block in TOP[name]:
            a = m.blocks[block].attn
            qbar, kbar = means[f"b{block}"]
            p = offset.delta(
                qbar * a.scale, kbar, r, intervene.parameters(r, "row", 1)[1]
            )
            table = torch.tensor(training[str(block)]["kernel"], device=r.device)[None]
            fields[id(a)], errors[str(block)] = tables(p, table, side)
        save(folder / "endpoints.json", errors)
        for key in ARMS:
            check()
            dest = folder / (key + ".npz")
            if dest.exists():
                continue
            matrices = []
            with intervene_at_size(m, TOP[name], fields, key):
                for (z, rope), (_, mask) in zip(cache, batches):
                    f = intervene.late(m, z, rope, True)
                    matrices.append(dense.counts(f, seg["w"], seg["b"], mask).sum(1))
            cm = torch.cat(matrices).cpu().numpy().astype(np.uint16)
            with np.load(ROOT / "gate" / name / "clean.npz") as record:
                truth = record["cm"].reshape(-1, 2, 2).sum(2)
            np.testing.assert_array_equal(cm.reshape(-1, 2, 2).sum(2), truth)
            dense.npwrite(dest, cm=cm)
            print(
                time.ctime(),
                name,
                size,
                key,
                round(dense.score(cm[:, None]), 4),
                flush=True,
            )
        del cache, batches, fields


if __name__ == "__main__":
    setup()
    pets.manifest, pets.out = gate_data.MANIFEST, gate_data.ZIP
    assert sha(pets.out.read_bytes()) == json.loads(pets.manifest.read_text())["sha256"]
    for checkpoint in ("small", "base"):
        run(checkpoint)
