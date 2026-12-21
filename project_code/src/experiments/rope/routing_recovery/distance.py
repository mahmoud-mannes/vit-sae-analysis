"""Independent task replication and local/distant routing decomposition."""
import json
import time
from contextlib import nullcontext

import numpy as np
import torch

import dense
import fresh_pets
import pets
from recovery_common import ROOT, TOP, check, embed, images, model, provenance, save, setup, sha, sim, ssdc
from coords import load_state, permute_cache, score
from intervene import early, edit, late
from localize import apply_readout, centroid
from partition import region, replace

OUT = ROOT / "distance"
REGIONS = ("r2", "random", "r1", "r4")
SOURCE = ["recovery_common.py", "env.sh", "intervene.py", "dense.py", "pets.py", "routes.py",
          "coords.py", "localize.py", "partition.py", "distance.py", "DISTANCE.md",
          "fresh_pets.py", "results/distance_split.json", "results/pets.json"]


def endpoints(m, group, sample, masks):
    z, r = sample
    z = z[:4]
    full = late(m, z, r, True)
    with edit(m, group, "keep_cz"):
        cz = late(m, z, r, True)
    errors = {}
    for name, mask in masks.items():
        for code, ref in ((0, cz), (7, full)):
            with replace(m, group, mask, code):
                actual = late(m, z, r, True)
            error = float((actual - ref).norm() / ref.norm())
            assert error < 1.e-4, (name, code, error)
            errors[f"{name}_{code}"] = error
    return errors


def intervention(m, heads, masks, key):
    if key == "clean":
        return nullcontext()
    if key in ("none", "cz", "m"):
        return edit(m, heads, "keep_" + key)
    region_name, code = key.split("_")
    return replace(m, heads, masks[region_name], int(code))


def natural_cache(m, data, window):
    cache = []
    for x, y in data:
        z, r = embed(m, x)
        cache.append((early(m, z, r, window == "recover"), r))
    return cache


def evaluate(m, data, cache, probe, seg, loc):
    cm, error, correct, counts, matrices = [], [], [], [], []
    for z, rope in cache["rpi"]:
        f = late(m, z, rope, True)
        counts.append(score(f, probe))
        matrices.append(sim(f))
    for (z, rope), (_, y) in zip(cache["imagenet"], data["imagenet"]):
        correct.append((late(m, z, rope).argmax(-1) == y.cuda()).byte())
    for (z, rope), (_, mask) in zip(cache["pets"], data["pets"]):
        for block in m.blocks[6:11]:
            z = block(z, rope=rope)
        f = m.blocks[11].norm1(z)
        cm.append(dense.counts(f[:, 1:], *seg, mask).sum(1))
        pooled = torch.stack((f[:, 1:].mean(1), f[:, 0]), 1)
        center, valid = centroid(mask)
        pred = apply_readout(pooled, loc["w"], loc["b"])[:, 0]
        error.append((pred[valid] - center[valid]).abs())
    out = dict(cm=torch.cat(cm).cpu().numpy().astype("uint16"),
               correct=torch.cat(correct).cpu().numpy(),
               error=torch.cat(error).cpu().numpy())
    if counts:
        out.update(probe=np.concatenate(counts), ssdc=ssdc(sum(matrices) / 1024))
    assert out["cm"].shape == (768, 4) and out["correct"].shape == (1024,)
    return out


@torch.no_grad()
def run(name):
    check()
    m, tf = model(name)
    folder = OUT / name
    probe_path = ROOT / "coords" / name / "recover" / "weights_clean_0.npz"
    loc_path = ROOT / "localize" / name / "natural" / "readout.npz"
    src = provenance(SOURCE + [str(probe_path), str(loc_path)])
    path = folder / "sources.json"
    if path.exists():
        assert json.loads(path.read_text()) == src
    save(path, src)
    probe, loc = load_state(probe_path), load_state(loc_path)
    seg = dense.fit(m, folder)
    saved = (pets.manifest, pets.out)
    try:
        pets.manifest, pets.out = fresh_pets.MANIFEST, fresh_pets.ZIP
        pet_data = list(dense.dataset(m, "distance", 224))
    finally:
        pets.manifest, pets.out = saved
    data = dict(pets=pet_data, imagenet=images(tf, 7072, 1024, 64))
    rpi = images(tf, 5048, 1024, 64)
    masks = {k: region(k).cuda() for k in REGIONS}
    for window in ("recover", "intact"):
        keys = ["clean", "cz", "m", "none"]
        if window == "recover":
            keys += [f"{k}_{code}" for k in REGIONS for code in range(1, 7)]
        out = folder / window
        jobs = [k for k in keys if not (out / (k + ".npz")).exists()]
        if not jobs:
            continue
        cache = {k: natural_cache(m, chunks, window) for k, chunks in data.items()}
        cache["rpi"] = permute_cache(m, rpi, True, 4312188) if window == "recover" else []
        save(out / "endpoints.json", endpoints(m, TOP[name], cache["pets"][0], masks))
        for key in jobs:
            check()
            with intervention(m, TOP[name], masks, key):
                result = evaluate(m, data, cache, probe, seg, loc)
            dense.npwrite(out / (key + ".npz"), **result)
            print(time.ctime(), name, window, key,
                  "mIoU", round(dense.score(result["cm"][:, None]), 3),
                  "top1", round(float(result["correct"].mean())*100, 3),
                  "ssdc", round(result.get("ssdc", 0), 4), flush=True)
        del cache
    print("peak MiB", torch.cuda.max_memory_allocated() // (2**20))


if __name__ == "__main__":
    setup()
    for archive, manifest in ((pets.out, pets.manifest), (fresh_pets.ZIP, fresh_pets.MANIFEST)):
        assert sha(archive.read_bytes()) == json.loads(manifest.read_text())["sha256"]
    for checkpoint in ("small", "base"):
        run(checkpoint)
