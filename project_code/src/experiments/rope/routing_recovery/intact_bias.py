"""Rescale only the fixed row term inside otherwise native patch attention."""

import json
import time
from contextlib import contextmanager
from functools import partial
from unittest.mock import patch

import numpy as np
import timm
import torch
from timm.layers import apply_rot_embed_cat as rotate

import dense
import distance
import fresh_pets
import intervene
import offset
import pets
import scale_bias
from recovery_common import ROOT, TOP, check, images, model, provenance, save, setup, sha
from coords import load_state

OUT = ROOT / "intact_bias"


def correct(a, q0, k0, v, r, axis, step, mode, permutation, *, shifts):
    """Correct only M. Derive the CLS weight before adding the bias."""
    assert axis == "row" and mode in (-1, 0, 1)
    q = rotate(q0[:, :, 1:], r) * a.scale
    k = rotate(k0[:, :, 1:], r)
    p = q @ k.transpose(-1, -2)
    c = q @ k0[:, :, :1].transpose(-1, -2)
    alpha = (c - p.logsumexp(-1, keepdim=True)).sigmoid()
    mix = (p + mode * shifts[id(a)]).softmax(-1) @ v[:, :, 1:]
    return mix + alpha * (v[:, :, :1] - mix), None


@contextmanager
def edit(m, group, shifts, sign):
    if sign is None:
        yield
    else:
        fn = partial(correct, shifts=shifts)
        with patch.object(intervene, "components", fn), intervene.edit(m, group, sign):
            yield


def corrections(m, name, means, kernels, r, side):
    shifts = {}
    for block in TOP[name]:
        a = m.blocks[block].attn
        qbar, kbar = means[f"b{block}"]
        active = intervene.parameters(r, "row", 1)[1]
        prior = offset.delta(qbar * a.scale, kbar, r, active)
        table = torch.tensor(kernels[str(block)]["kernel"], device=r.device)[None]
        bias, _ = scale_bias.tables(prior, table, side)
        shifts[id(a)] = bias["scaled"] - bias["fixed"]
    return shifts


def evaluate(m, cache, data, seg):
    counts, correct_labels = [], []
    for (z, r), (_, mask) in zip(cache["pets"], data["pets"]):
        f = intervene.late(m, z, r, True)
        counts.append(dense.counts(f, seg["w"], seg["b"], mask).sum(1))
    for (z, r), (_, target) in zip(cache["imagenet"], data["imagenet"]):
        correct_labels.append(
            (intervene.late(m, z, r).argmax(1) == target.cuda()).byte()
        )
    cm = torch.cat(counts).cpu().numpy().astype(np.uint16)
    top1 = torch.cat(correct_labels).cpu().numpy()
    assert cm.shape == (768, 4) and top1.shape == (1024,)
    return cm, top1


@torch.no_grad()
def run(name):
    folder = OUT / name
    base = ROOT / "offset" / name
    head = ROOT / "distance" / name / "head.npz"
    files = [base / "kernels.json", base / "means.npz", head]
    src = provenance(
        distance.SOURCE
        + [
            "gate.py",
            "gate_data.py",
            "offset.py",
            "scale_bias.py",
            "intact_bias.py",
            "INTACT.md",
            *map(str, files),
        ]
    )
    path = folder / "sources.json"
    if path.exists():
        assert json.loads(path.read_text()) == src
    save(path, src)
    m, tf = model(name)
    means, seg = load_state(base / "means.npz"), load_state(head)
    kernels = json.loads((base / "kernels.json").read_text())
    for size, batch in [(224, 64), (320, 32), (448, 16)]:
        check()
        cfg = timm.data.resolve_model_data_config(m)
        cfg["input_size"] = (3, size, size)
        transform = timm.data.create_transform(**cfg, is_training=False)
        if size == 224:
            assert str(tf) == str(transform)
        data = {
            "pets": list(dense.dataset(m, "distance", size)),
            "imagenet": images(transform, 7072, 1024, batch),
        }
        for window in ("intact", "recover"):
            dest = folder / str(size) / window
            cache = {k: distance.natural_cache(m, v, window) for k, v in data.items()}
            z, r = cache["imagenet"][0]
            shifts = corrections(m, name, means, kernels, r, size // 16)
            magnitude = max(float(v.abs().max()) for v in shifts.values())
            assert (magnitude < 1e-4) == (size == 224)
            reference = intervene.late(m, z[:4], r)
            with edit(m, TOP[name], shifts, 0):
                trial = intervene.late(m, z[:4], r)
            error = float((trial - reference).norm() / reference.norm())
            assert error < 1e-4
            save(
                dest / "endpoints.json",
                {"identity": error, "max_correction": magnitude},
            )
            with np.load(ROOT / "distance" / name / window / "clean.npz") as record:
                truth = record["cm"].reshape(768, 2, 2).sum(2)
                for key, sign in [("clean", None), ("rescaled", 1), ("reverse", -1)]:
                    check()
                    out = dest / (key + ".npz")
                    if out.exists():
                        continue
                    with edit(m, TOP[name], shifts, sign):
                        cm, y = evaluate(m, cache, data, seg)
                    np.testing.assert_array_equal(cm.reshape(768, 2, 2).sum(2), truth)
                    if size == 224 and key == "clean":
                        np.testing.assert_array_equal(record["cm"], cm)
                        np.testing.assert_array_equal(record["correct"], y)
                    dense.npwrite(out, cm=cm, correct=y)
                    print(
                        time.ctime(),
                        name,
                        size,
                        window,
                        key,
                        round(dense.score(cm[:, None]), 4),
                        round(float(y.mean()) * 100, 4),
                        flush=True,
                    )
            del cache, shifts
        del data


if __name__ == "__main__":
    setup()
    pets.manifest, pets.out = fresh_pets.MANIFEST, fresh_pets.ZIP
    assert sha(pets.out.read_bytes()) == json.loads(pets.manifest.read_text())["sha256"]
    for checkpoint in ("small", "base"):
        run(checkpoint)
