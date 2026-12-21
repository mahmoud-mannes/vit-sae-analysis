"""Decompose the row score change by bilinearity of the attention logits."""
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
import fresh_pets
import intervene
import pets
from recovery_common import ROOT, TOP, check, images, model, provenance, save, setup, sha
from coords import load_state, permute_cache

OUT = ROOT / "offset"


def delta(q, k, r, active):
    """Patch logits with rotation on both axes minus column-only logits."""
    qr, kr = rotate(q, r), rotate(k, r)
    qoff = torch.where(active, q, qr)
    koff = torch.where(active, k, kr)
    return qr @ kr.transpose(-1, -2) - qoff @ koff.transpose(-1, -2)


def offset_controls(bias, side=14):
    idx = torch.arange(side*side, device=bias.device)
    row = idx // side
    shift = row[:, None] - row
    table = torch.stack([bias[..., shift == d].mean(-1) for d in range(1-side, side)], -1)
    reconstructed = table[..., shift + side - 1]
    error = float((reconstructed-bias).abs().max())
    assert error < 1e-4, error
    perm = torch.randperm(side-1, generator=torch.Generator().manual_seed(41963)) + 1
    lookup = torch.cat((torch.zeros(1, dtype=torch.long), perm)).to(bias.device)
    scrambled = table[..., shift.sign()*lookup[shift.abs()] + side-1]
    mirror = bias.transpose(-1, -2)
    return dict(even=(bias+mirror)/2, odd=(bias-mirror)/2, scrambled=scrambled), table, error


def training_means(m, group, cache):
    """No test inputs. Compute a constant vector per head, pooling all sites."""
    sums = {i: 0 for i in group}
    n = 0
    for z, r in cache:
        n += len(z) * len(r)
        for i in range(6, max(group)+1):
            block = m.blocks[i]
            if i in group:
                a = block.attn
                norm = block.norm1(z)
                q, k, _ = a.qkv(norm).reshape(len(z), z.shape[1], 3, a.num_heads, -1).permute(2,0,3,1,4)
                pair = torch.stack((a.q_norm(q), a.k_norm(k)))[:, :, group[i], 1:]
                sums[i] = sums[i] + pair.sum((1, 3), dtype=torch.float64)
            z = block(z, rope=r)
    assert n == 600*196
    return {i: (s/n).float()[:, None, :, None, :] for i, s in sums.items()}


def prepare_tables(m, means, r, folder):
    table, diagnostics = {}, {}
    active = intervene.parameters(r, "row", 1)[1]
    for block, pair in means.items():
        a = m.blocks[block].attn
        qbar, kbar = pair
        qbar = qbar * a.scale
        prior = delta(qbar, kbar, r, active)
        controls, kernel, err = offset_controls(prior)
        table[id(a)] = (qbar, kbar, prior, controls, active)
        diagnostics[str(block)] = dict(max_error=err, kernel=kernel[0].cpu().tolist())
    save(folder / "kernels.json", diagnostics)
    dense.npwrite(folder / "means.npz", **{f"b{k}": v.cpu().numpy() for k,v in means.items()})
    return table


def terms(a, q0, k0, v, r, axis, step, mode, permutation, *, table, code):
    assert axis == "row" and mode == "offset"
    qbar, kbar, prior, controls, active = table[id(a)]
    q, k = q0[:, :, 1:] * a.scale, k0[:, :, 1:]
    qr, kr = rotate(q, r), rotate(k, r)
    clean = qr @ kr.transpose(-1, -2)
    c = qr @ k0[:, :, :1].transpose(-1, -2)
    alpha = (c-clean.logsumexp(-1, keepdim=True)).sigmoid()
    logits = torch.where(active, q, qr) @ torch.where(active, k, kr).transpose(-1, -2)
    if isinstance(code, str):
        logits = logits + controls[code]
    else:
        if code & 1:
            logits = logits + prior
        if code & 2:
            logits = logits + delta(q-qbar, kbar, r, active)
        if code & 4:
            logits = logits + delta(qbar, k-kbar, r, active)
        if code & 8:
            logits = logits + delta(q-qbar, k-kbar, r, active)
    mix = logits.softmax(-1) @ v[:, :, 1:]
    return mix + alpha*(v[:, :, :1]-mix), None


@contextmanager
def replace(m, group, table, code):
    fn = partial(terms, table=table, code=code)
    with patch.object(intervene, "components", fn), intervene.edit(m, group, "offset"):
        yield


def validate(m, group, table, sample):
    z, r = sample
    z = z[:4]
    clean = intervene.late(m, z, r, True)
    with intervene.edit(m, group, "keep_cz"):
        off = intervene.late(m, z, r, True)
    errors = {}
    for code, ref in [(0, off), (15, clean)]:
        with replace(m, group, table, code):
            actual = intervene.late(m, z, r, True)
        err = float((actual-ref).norm()/ref.norm())
        assert err < 1e-4, err
        errors[str(code)] = err
    return errors


@torch.no_grad()
def run(name):
    check()
    folder = OUT / name
    parent = ROOT / "distance" / name
    probe_path = ROOT / "coords" / name / "recover" / "weights_clean_0.npz"
    loc_path = ROOT / "localize" / name / "natural" / "readout.npz"
    head_path = parent / "head.npz"
    src = provenance(distance.SOURCE + ["offset.py", "OFFSET.md",
                                       str(probe_path), str(loc_path), str(head_path)])
    path = folder / "sources.json"
    if path.exists():
        assert json.loads(path.read_text()) == src
    save(path, src)
    m, tf = model(name)
    group = TOP[name]
    train = permute_cache(m, images(tf, 6072, 600, 50), True, 917412)
    means = training_means(m, group, train)
    table = prepare_tables(m, means, train[0][1], folder)
    del train
    probe, loc = load_state(probe_path), load_state(loc_path)
    head = load_state(head_path)
    seg = head["w"], head["b"]
    data = dict(pets=list(dense.dataset(m, "distance", 224)), imagenet=images(tf, 7072, 1024, 64))
    cache = {k: distance.natural_cache(m, chunks, "recover") for k, chunks in data.items()}
    cache["rpi"] = permute_cache(m, images(tf, 5048, 1024, 64), True, 4312188)
    save(folder / "endpoints.json", validate(m, group, table, cache["pets"][0]))
    # The two endpoints are shared with the identical inputs in distance.py.
    for code in [1, 14, "even", "odd", "scrambled", *range(2, 14)]:
        check()
        dest = folder / (str(code) + ".npz")
        if dest.exists():
            continue
        with replace(m, group, table, code):
            result = distance.evaluate(m, data, cache, probe, seg, loc)
        dense.npwrite(dest, **result)
        print(time.ctime(), name, code, round(dense.score(result["cm"][:, None]), 3),
              round(float(result["correct"].mean())*100, 3), round(result["ssdc"], 4), flush=True)


if __name__ == "__main__":
    setup()
    pets.manifest, pets.out = fresh_pets.MANIFEST, fresh_pets.ZIP
    assert sha(pets.out.read_bytes()) == json.loads(pets.manifest.read_text())["sha256"]
    for checkpoint in ("small", "base"):
        run(checkpoint)
