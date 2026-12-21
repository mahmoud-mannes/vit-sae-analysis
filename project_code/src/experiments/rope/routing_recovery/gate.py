"""Hold-out test of a fixed relative bias, separate from both inputs to the CLS gate."""

import json
import time
from contextlib import contextmanager
from functools import partial
from unittest.mock import patch

import numpy as np
import torch
from timm.layers import apply_rot_embed_cat as rotate

import dense
import distance
import gate_data
import intervene
import offset
import pets
from recovery_common import ROOT, TOP, check, images, model, provenance, save, setup, sha, sim, ssdc
from coords import load_state, permute_cache, score
from localize import apply_readout, centroid

OUT = ROOT / "gate"
FACTORIAL = ("none", "c", "z", "cz", "m", "cm", "zm", "clean")
ARMS = FACTORIAL + ("fixed", "fixed_cz", "mirror", "frame") + tuple(
    f"{k}_{i}" for k in ("scramble", "frame") for i in range(3)
)


def templates(kernel):
    """kernel is heads x 27 with ordered signed offsets -13,...,+13."""
    assert kernel.ndim == 2 and kernel.shape[-1] == 27
    rows = torch.arange(14, device=kernel.device)
    bias = kernel[:, rows[:, None] - rows + 13]
    frame = bias.logsumexp(-1)
    frame = frame - frame.mean(-1, keepdim=True)

    def expand(x):
        return x.repeat_interleave(14, dim=1).repeat_interleave(14, dim=2)[None]

    def column(x):
        return x.repeat_interleave(14, dim=1)[None, :, :, None]

    result = {"fixed": expand(bias), "mirror": expand(bias.transpose(1, 2)),
              "frame": column(frame)}
    for i in range(3):
        perm = torch.randperm(14, generator=torch.Generator().manual_seed(1760 + i))
        result[f"scramble_{i}"] = expand(bias[:, perm][:, :, perm])
        result[f"frame_{i}"] = column(frame[:, perm])
    return result


def modified(a, q0, k0, v, r, axis, step, mode, permutation, *, fields):
    assert axis == "row" and len(r) == 196
    _, active = intervene.parameters(r, axis, 1)
    q = rotate(q0[:, :, 1:], r) * a.scale
    k = rotate(k0[:, :, 1:], r)
    qoff = torch.where(active, q0[:, :, 1:] * a.scale, q)
    koff = torch.where(active, k0[:, :, 1:], k)
    p = qoff @ koff.transpose(-1, -2)
    c = qoff @ k0[:, :, :1].transpose(-1, -2)
    z = p.logsumexp(-1, keepdim=True)
    if mode == "fixed_cz":
        c = q @ k0[:, :, :1].transpose(-1, -2)
        z = (q @ k.transpose(-1, -2)).logsumexp(-1, keepdim=True)
        mode = "fixed"
    if mode.startswith("frame"):
        z = z + fields[id(a)][mode]
    else:
        p = p + fields[id(a)][mode]
    mix = p.softmax(-1) @ v[:, :, 1:]
    return mix + (c - z).sigmoid() * (v[:, :, :1] - mix), None


@contextmanager
def intervention(m, group, fields, key):
    if key == "clean":
        yield
    elif key in FACTORIAL:
        with intervene.edit(m, group, "keep_" + key):
            yield
    else:
        fn = partial(modified, fields=fields)
        with patch.object(intervene, "components", fn), intervene.edit(m, group, key):
            yield


def validate(m, group, fields, sample, means):
    # Compare the 27-entry table against the original bilinear expansion.
    z, r = sample
    z = z[:8]
    table = {}
    active = intervene.parameters(r, "row", 1)[1]
    for block in group:
        a = m.blocks[block].attn
        qbar, kbar = means[f"b{block}"]
        prior = offset.delta(qbar * a.scale, kbar, r, active)
        torch.testing.assert_close(fields[id(a)]["fixed"], prior, atol=1e-4, rtol=0)
        table[id(a)] = (qbar * a.scale, kbar, prior, {}, active)
    with offset.replace(m, group, table, 1):
        ref = intervene.late(m, z, r, True)
    with intervention(m, group, fields, "fixed_cz"):
        got = intervene.late(m, z, r, True)
    error = float((got - ref).norm() / ref.norm())
    assert error < 1e-4
    return dict(offset_relative_error=error)


def evaluate(m, data, cache, probes, seg, loc, constant):
    counts, matrices, correct, confusion, errors, baseline = [], [], [], [], [], []
    for z, r in cache["rpi"]:
        f = intervene.late(m, z, r, True)
        counts.append(np.stack([score(f, state) for state in probes]))
        matrices.append(sim(f))
    for (z, r), (_, y) in zip(cache["imagenet"], data["imagenet"]):
        correct.append((intervene.late(m, z, r).argmax(-1) == y.cuda()).byte())
    for (z, r), (_, mask) in zip(cache["pets"], data["pets"]):
        for block in m.blocks[6:11]:
            z = block(z, rope=r)
        f = m.blocks[11].norm1(z)
        confusion.append(dense.counts(f[:, 1:], *seg, mask).sum(1))
        y, valid = centroid(mask)
        pooled = torch.stack((f[:, 1:].mean(1), f[:, 0]), 1)
        pred = apply_readout(pooled, loc["w"], loc["b"])[:, 0]
        errors.append((pred[valid] - y[valid]).abs())
        baseline.append((constant - y[valid]).abs())
    result = dict(probe=np.concatenate(counts, axis=1), ssdc=ssdc(sum(matrices)/1024),
                  cm=torch.cat(confusion).cpu().numpy().astype("uint16"),
                  correct=torch.cat(correct).cpu().numpy(), error=torch.cat(errors).cpu().numpy(),
                  constant=torch.cat(baseline).cpu().numpy())
    assert result["probe"].shape == (3, 1024, 3)
    assert result["correct"].shape == (5000,) and result["cm"].shape == (768, 4)
    return result


@torch.no_grad()
def run(name):
    check()
    folder = OUT / name
    base = ROOT / "offset" / name
    head = ROOT / "distance" / name / "head.npz"
    loc = ROOT / "localize" / name / "natural"
    probe_files = [ROOT / "coords" / name / "recover" / f"weights_clean_{i}.npz" for i in range(3)]
    inputs = [head, loc/"readout.npz", loc/"fit.json", base/"kernels.json", base/"means.npz",
              gate_data.MANIFEST, *probe_files]
    src = provenance(distance.SOURCE + ["gate.py", "gate_data.py", "GATE.md", "offset.py"]
                     + list(map(str, inputs)))
    path = folder / "sources.json"
    if path.exists():
        assert json.loads(path.read_text()) == src
    save(path, src)
    m, tf = model(name)
    group = TOP[name]
    kernels = json.loads((base/"kernels.json").read_text())
    fields = {id(m.blocks[i].attn): templates(torch.tensor(kernels[str(i)]["kernel"], device="cuda"))
              for i in group}
    probes = list(map(load_state, probe_files))
    seg = load_state(head)
    constant = torch.tensor(json.loads((loc/"fit.json").read_text())["constant"], device="cuda")
    pooled = load_state(loc/"readout.npz")
    batches = images(tf, 9120, 5001, 64)
    # Preflight found an exact JPEG repeat of row 3088. Take the next unused row.
    batch, which = divmod(12017 - 9120, 64)
    x, y = batches[batch]
    keep = torch.arange(len(y)) != which
    batches[batch] = x[keep], y[keep]
    data = dict(pets=list(dense.dataset(m, "gate", 224)), imagenet=batches)
    cache = {k: distance.natural_cache(m, v, "recover") for k, v in data.items()}
    cache["rpi"] = permute_cache(m, images(tf, 8096, 1024, 64), True, 781599)
    save(folder / "endpoints.json",
         validate(m, group, fields, cache["rpi"][0], load_state(base/"means.npz")))
    for key in ARMS:
        check()
        dest = folder / (key + ".npz")
        if dest.exists():
            continue
        with intervention(m, group, fields, key):
            result = evaluate(m, data, cache, probes, (seg["w"], seg["b"]), pooled, constant)
        dense.npwrite(dest, **result)
        print(time.ctime(), name, key, "mIoU", round(dense.score(result["cm"][:, None]), 3),
              "top1", round(float(result["correct"].mean())*100, 3),
              "SSDC", round(result["ssdc"], 4), "probes",
              (result["probe"].mean((0, 1))/1.96).round(3).tolist(), flush=True)


if __name__ == "__main__":
    setup()
    pets.manifest, pets.out = gate_data.MANIFEST, gate_data.ZIP
    assert sha(pets.out.read_bytes()) == json.loads(pets.manifest.read_text())["sha256"]
    for checkpoint in ("small", "base"):
        run(checkpoint)
