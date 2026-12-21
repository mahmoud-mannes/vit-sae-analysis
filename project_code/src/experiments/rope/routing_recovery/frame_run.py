"""Frozen localization and dense evaluation for the two rotation windows."""

import json

import dense
import frame_data
import intervene
import localize as loc
import numpy as np
import pets
import torch
from recovery_common import ROOT, check, embed, model, provenance, save, setup
from window_check import through_last
from window_edit import ARMS, window

SOURCES = [
    "FRAME.md",
    "frame_data.py",
    "frame_run.py",
    "localize.py",
    "window_edit.py",
    "window_check.py",
    "rb7_eval.py",
    "intervene.py",
    "recovery_common.py",
    "dense.py",
    "pets.py",
    "routes.py",
    "env.sh",
    "wheels.lock",
    "results/environment.json",
    "results/frame_data.json",
]
DIGEST = "2615e6ecde9816a282b6733daac7e6cc74b2173e24cb74e6c83b4b44cf673361"


def start():
    setup()
    pets.manifest, pets.out = frame_data.MANIFEST, frame_data.ZIP
    assert (
        frame_data.digest(pets.out)
        == json.loads(pets.manifest.read_text())["sha256"]
        == DIGEST
    )
    import fetch

    for name in ("base", "small"):
        fetch.fetch(name + ".safetensors")


def lock(folder, sources):
    record = folder / "sources.json"
    src = provenance(sources)
    if record.exists():
        assert json.loads(record.read_text()) == src
    save(record, src)


def targets(mask):
    center, valid = loc.centroid(mask)
    p = torch.arange(224, device=mask.device)

    def midpoint(dim):
        occupied = (mask == 1).any(dim)
        return (
            torch.where(occupied, p, 224).amin(1)
            + torch.where(occupied, p, -1).amax(1)
            + 1
        ) / 448

    return torch.stack([center, torch.stack([midpoint(2), midpoint(1)], -1)], 1), valid


def box_fit(m, folder):
    path = folder / "readout.npz"
    if not path.exists():
        data = []
        for split in ("train", "dev"):
            features, labels = [], []
            for x, mask in dense.dataset(m, split, 224):
                y, valid = targets(mask)
                z, r = embed(m, x[valid.cpu()])
                features.append(loc.readouts(m, intervene.early(m, z, r, False), r))
                labels.append(y[valid, 1])
            data.append((torch.cat(features), torch.cat(labels)))
        (f, y), (val, target) = data
        fits = [loc.fit_one(f[:, i], y, val[:, i], target) for i in (0, 1)]
        dense.npwrite(
            path,
            w=torch.stack([t[0] for t in fits]).cpu().numpy(),
            b=torch.stack([t[1] for t in fits]).cpu().numpy(),
        )
        save(
            folder / "fit.json",
            {"constant": y.mean(0).tolist(), "readouts": [t[2] for t in fits]},
        )
    with np.load(path) as d:
        return tuple(torch.as_tensor(d[k], device="cuda") for k in ("w", "b"))


def heads(m, folder):
    return (
        loc.fit(m, folder / "tiles", "tiles"),
        loc.fit(m, folder / "natural", "natural"),
        box_fit(m, folder / "box"),
        dense.fit(m, folder / "dense"),
    )


def cached(m, recover=True, original=False):
    def encode(x):
        z, r = embed(m, x)
        return intervene.early(m, z, r, recover), r

    samples = {}
    for split in ("original",) if original else ("dev", "test"):
        samples[split] = [encode(x) for x, _, _ in loc.samples(m, "tiles", split)]
    if not original:
        samples["natural"] = [
            (*encode(x), mask) for x, mask in dense.dataset(m, "test", 224)
        ]
    return samples


def predict(m, data, head):
    return (
        torch.cat([loc.apply_readout(loc.readouts(m, z, r), *head) for z, r in data])
        .cpu()
        .numpy()
        .reshape(-1, 4, 2, 2)
    )


def evaluate(m, samples, readouts):
    tile, centroid, box, seg = readouts
    result = {
        key: predict(m, data, tile) for key, data in samples.items() if key != "natural"
    }
    if "natural" in samples:
        pred, counts = [], []
        for z, r, mask in samples["natural"]:
            for block in m.blocks[6:11]:
                z = block(z, rope=r)
            f = m.blocks[11].norm1(z)
            pooled = torch.stack((f[:, 1:].mean(1), f[:, 0]), 1)
            pred.append(
                torch.stack(
                    [loc.apply_readout(pooled, *head) for head in (centroid, box)], 1
                )
            )
            counts.append(dense.counts(f[:, 1:], *seg, mask).sum(1))
        result.update(
            natural=torch.cat(pred).cpu().numpy(),
            cm=torch.cat(counts).cpu().numpy().astype("uint16"),
        )
    assert all(np.isfinite(arr).all() for arr in result.values())
    return result


def run(name):
    check()
    out = ROOT / "frame" / name
    lock(out, SOURCES)
    m, _ = model(name)
    readouts = heads(m, out)
    for recover in (True, False):
        tasks = (
            [("full", through_last, a) for a in ARMS]
            + [("short", window, a) for a in ARMS if a != "mgr"]
            if recover
            else [("intact", None, None)]
        )
        jobs = [
            (out / (tag + ("_" + a if a else "") + ".npz"), ctx, a)
            for tag, ctx, a in tasks
        ]
        if all(p.exists() for p, _, _ in jobs):
            continue
        samples = cached(m, recover)
        original = cached(m, recover, True)
        if not recover:
            masks = torch.cat([mask for _, _, mask in samples["natural"]])
            y, valid = targets(masks)
            dense.npwrite(
                out / "targets.npz", y=y.cpu().numpy(), valid=valid.cpu().numpy()
            )
        for path, ctx, a in jobs:
            check()
            if path.exists():
                continue
            if ctx is None:
                v = evaluate(m, {**samples, **original}, readouts)
            else:
                with ctx(m, name, a):
                    v = evaluate(m, samples, readouts)
                    if ctx == through_last and a in ("off", "mgr"):
                        v.update(evaluate(m, original, readouts))
            dense.npwrite(path, **v)
            print(name, path.stem, round(dense.score(v["cm"][:, None]), 4), flush=True)
        del samples, original


if __name__ == "__main__":
    start()
    with torch.no_grad():
        for checkpoint in ("base", "small"):
            run(checkpoint)
