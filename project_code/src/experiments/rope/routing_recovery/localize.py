"""Frozen, order-invariant readouts for natural and translated Oxford Pets."""
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import pets
from recovery_common import ROOT, TOP, check, embed, model, provenance, save, setup, sha
from dense import dataset, npwrite
from intervene import early, edit
from routes import make_mode

OUT = ROOT / "localize"
POSITIONS = ((1, 3), (5, 3), (3, 1), (3, 5))
PENALTIES = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)
SOURCES = ["recovery_common.py", "env.sh", "dense.py", "pets.py", "intervene.py", "routes.py",
           "localize.py", "LOCALIZATION.md", "results/pets.json"]


def centroid(mask):
    foreground = (mask == 1).float()
    pos = (torch.arange(224, device=mask.device) + 0.5) / 224
    total = foreground.sum((1, 2))
    sums = torch.stack([foreground.sum(dim) @ pos for dim in (2, 1)], -1)
    return sums / total.clamp_min(1)[:, None], total > 0


def tiles(x):
    """Image-major order. All four placements contain identical input patches."""
    small = F.interpolate(x, size=(128, 128), mode="bicubic", align_corners=False, antialias=True)
    canvas = x.new_zeros(len(x), 4, 3, 224, 224)
    for k, (i, j) in enumerate(POSITIONS):
        canvas[:, k, :, 16*i:16*i+128, 16*j:16*j+128] = small
    y = (torch.tensor(POSITIONS, device=x.device, dtype=x.dtype) + 4) / 14
    return canvas.flatten(0, 1), y.repeat(len(x), 1)


def samples(m, task, split):
    n = 0
    for x, mask in dataset(m, split, 224):
        if task == "natural":
            y, valid = centroid(mask)
            ids = torch.arange(n, n + len(x))[valid.cpu()]
            yield x[valid.cpu()], y[valid], ids.numpy()
        else:
            if split == "train" and n >= 768:
                break
            for i in range(0, len(x), 16):
                xx, yy = tiles(x[i:i+16])
                ids = np.arange(n + i, n + i + len(xx) // 4).repeat(4)
                yield xx, yy.cuda(), ids
        n += len(x)


def readouts(m, z, r, floor=False):
    for block in m.blocks[6:11]:
        z = block(z, rope=None if floor else r)
    f = m.blocks[11].norm1(z)
    return torch.stack((f[:, 1:].mean(1), f[:, 0]), 1)


def fit_one(x, y, val, target):
    """Ridge on pooled features, then fold standardization into the coefficients."""
    x, y, val, target = (v.double() for v in (x, y, val, target))
    mu, sd = x.mean(0), x.std(0).clamp_min(1e-6)
    z = (x-mu)/sd
    gram = z.T @ z / len(z)
    center = y.mean(0)
    xy = z.T @ (y-center) / len(z)
    trials = []
    for lam in PENALTIES:
        w = torch.linalg.solve(gram + lam*torch.eye(len(gram), device=x.device), xy) / sd[:, None]
        b = center - mu @ w
        mse = float((val @ w + b - target).square().mean())
        trials.append((mse, lam, w.float(), b.float()))
    _, lam, w, b = min(trials, key=lambda t: t[0])
    return w, b, dict(penalty=lam, validation_mse=[v[0] for v in trials])


def fit(m, folder, task):
    path = folder / "readout.npz"
    if path.exists() and (folder / "fit.json").exists():
        with np.load(path) as f:
            return tuple(torch.as_tensor(f[k], device="cuda") for k in ("w","b"))
    data = {}
    log = {}
    for split in ("train", "dev"):
        features, labels = [], []
        for x, y, _ in samples(m, task, split):
            z, r = embed(m, x)
            features.append(readouts(m, early(m, z, r, False), r))
            labels.append(y)
        data[split] = (torch.cat(features), torch.cat(labels))
        log[split] = len(data[split][1])
    f, y = data["train"]
    val, target = data["dev"]
    log["constant"] = y.mean(0).tolist()
    fits = [fit_one(f[:, i], y, val[:, i], target) for i in (0, 1)]
    log["readouts"] = [fit[2] for fit in fits]
    w, b = [torch.stack([fit[i] for fit in fits]) for i in (0, 1)]
    npwrite(path, w=w.cpu().numpy(), b=b.cpu().numpy())
    save(folder / "fit.json", log)
    return w, b


def init_cache(m, task, window):
    cache, labels, ids = [], [], []
    for x, y, ix in samples(m, task, "test"):
        z, r = embed(m, x)
        cache.append((early(m, z, r, window == "recover"), r))
        labels.append(y.cpu().numpy())
        ids.append(ix)
    return cache, np.concatenate(labels), np.concatenate(ids)


def apply_readout(f, w, b):
    return (f.transpose(0, 1) @ w).transpose(0, 1) + b


def conditions(name, window):
    yield "clean", {}, "same", "row"
    for key in ("none", "m", "cz", "col_m", "col_cz"):
        axis = "col" if key.startswith("col_") else "row"
        yield key, TOP[name], "keep_" + key.removeprefix("col_"), axis
    if window == "recover":
        yield "floor", {}, "same", "row"
        for kind in ("range", "within"):
            yield kind, TOP[name], kind, "row"


@torch.no_grad()
def run(name):
    m, _ = model(name)
    for task in ("natural", "tiles"):
        check()
        folder = OUT / name / task
        src = provenance(SOURCES)
        info = folder / "sources.json"
        if info.exists():
            assert src == json.loads(info.read_text())
        save(info, src)
        w, b = fit(m, folder, task)
        for window in ("recover", "intact"):
            check()
            jobs = [spec for spec in conditions(name, window)
                    if not (folder / window / (spec[0] + ".npz")).exists()]
            if not jobs:
                continue
            cache, target, ids = init_cache(m, task, window)
            npwrite(folder / window / "labels.npz", y=target, ids=ids)
            for key, group, kind, axis in jobs:
                with edit(m, group, make_mode(m, group, kind, {}), axis):
                    pred = torch.cat([apply_readout(readouts(m, z, r, key=="floor"), w, b)
                                      for z, r in cache]).cpu().numpy()
                assert np.isfinite(pred).all()
                if task == "tiles":
                    f = pred.reshape(-1, 4, 2, 2)
                    diff = np.stack([f[:, 1, :, 0]-f[:, 0, :, 0], f[:, 3, :, 1]-f[:, 2, :, 1]], -1)
                    if key == "floor":
                        assert np.abs(diff).max() < 1e-4, np.abs(diff).max()
                    metric = diff.mean(0) * 14/4
                else:
                    metric = np.abs(pred - target[:, None]).mean(0)*100
                npwrite(folder / window / (key + ".npz"), pred=pred)
                print(time.ctime(), name, task, window, key, metric.round(4).tolist(), flush=True)
            del cache


if __name__ == "__main__":
    setup()
    assert sha(Path(pets.out).read_bytes()) == json.loads(pets.manifest.read_text())["sha256"]
    for checkpoint in ("small", "base"):
        run(checkpoint)
