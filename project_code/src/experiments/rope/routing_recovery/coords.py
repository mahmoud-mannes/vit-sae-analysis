"""Linear position probes before and after the RB-7 restorations. See COORDINATES.md."""
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from recovery_common import ROOT, TOP, check, images, model, provenance, save, setup, sim, ssdc
from dense import npwrite
from intervene import early, edit, late
from routes import make_mode

CLASSES = (196, 14, 14)
OUT = ROOT / "coords"
KEYS = ("clean", "m", "cz", "none", "col_m", "col_cz")
SOURCES = ["recovery_common.py", "env.sh", "fetch.py", "routes.py", "intervene.py", "dense.py",
           "coords.py", "COORDINATES.md"]


def labels(indices):
    return torch.stack((indices, indices // 14, indices % 14), -1)


@torch.no_grad()
def permute_cache(m, data, recovery, seed):
    """Draw a separate permutation per image. Preserve the order used by bridge.py."""
    gen = torch.Generator().manual_seed(seed)
    cached = []
    for x, _ in data:
        perm = torch.stack([torch.randperm(196, generator=gen) for _ in x]).cuda()
        f = m.patch_embed(x.cuda())
        f = f.flatten(1, 2).gather(1, perm[..., None].expand(-1, -1, f.shape[-1])).reshape_as(f)
        z, rope = m._pos_embed(f)
        cached.append((early(m, m.norm_pre(z), rope, recovery), rope))
    return cached


@torch.no_grad()
def features(m, name, cache, arm):
    if arm == "floor":
        result = []
        for z, _ in cache:
            for block in m.blocks[6:11]:
                z = block(z, rope=None)
            result.append(m.blocks[11].norm1(z)[:, 1:])
        return torch.cat(result)
    axis = "col" if arm.startswith("col_") else "row"
    group = {} if arm in ("clean", "random_labels") else TOP[name]
    kind = arm if arm in ("range", "within") else "keep_" + arm.removeprefix("col_")
    with edit(m, group, make_mode(m, group, kind, {}), axis):
        return torch.cat([late(m, z, r, probe=True) for z, r in cache])


def predict(logits):
    return torch.stack([t.argmax(-1) for t in logits.split(CLASSES, dim=-1)], dim=-1)


def train(features, seed, random_labels=False):
    """Disjoint rows of one linear map train under separate softmax losses."""
    assert features.shape[:2] == (800, 196)
    torch.manual_seed(seed)
    x = features[:600].flatten(0, 1)
    mu, sd = x.mean(0), x.std(0).clamp_min(1e-6)
    tr = (x - mu) / sd
    va = (features[600:].flatten(0, 1) - mu) / sd
    indices = torch.arange(196, device=x.device)
    y = labels(indices.repeat(600))
    if random_labels:
        gen = torch.Generator().manual_seed(30149)
        y = labels(torch.cat([torch.randperm(196, generator=gen) for _ in range(600)]).to(x.device))
    target = labels(indices.repeat(200))
    head = torch.nn.Linear(x.shape[1], sum(CLASSES)).to(x.device)
    opt = torch.optim.AdamW(head.parameters(), lr=0.005)
    best = [-1.] * 3
    epochs = [0] * 3
    weight, bias = torch.empty_like(head.weight), torch.empty_like(head.bias)
    for epoch in range(1, 21):
        for ids in torch.randperm(len(tr), device=x.device).split(512):
            opt.zero_grad(set_to_none=True)
            logits = head(tr[ids]).split(CLASSES, dim=-1)
            yy = y[ids]
            loss = sum(F.cross_entropy(logit, yy[:, i]) for i, logit in enumerate(logits))
            loss.backward()
            opt.step()
        with torch.no_grad():
            acc = (predict(head(va)) == target).float().mean(0).tolist()
            start = 0
            for i, k in enumerate(CLASSES):
                region = slice(start, start + k)
                if acc[i] > best[i]:
                    best[i], epochs[i] = acc[i], epoch
                    weight[region] = head.weight[region]
                    bias[region] = head.bias[region]
                start += k
    return dict(mu=mu, sd=sd, weight=weight, bias=bias), dict(epoch=epochs, val=best)


@torch.no_grad()
def score(f, state):
    idx = torch.arange(196, device=f.device)
    ncorrect = []
    for chunk in f.split(64):
        logits = F.linear((chunk - state["mu"]) / state["sd"], state["weight"], state["bias"])
        assert torch.isfinite(logits).all()
        ncorrect.append((predict(logits) == labels(idx)).sum(1))
    return torch.cat(ncorrect).cpu().numpy().astype(np.uint8)


def load_state(path):
    with np.load(path, allow_pickle=False) as archive:
        return {k: torch.as_tensor(archive[k], device="cuda") for k in archive.files}


def seeds(window, arm):
    return (0, 1, 2) if window == "recover" and arm in ("clean", "m", "cz") else (0,)


def run(name):
    m, tf = model(name)
    data = images(tf, 6072, 1000, 50)
    transfer = images(tf, 5048, 1024, 64)
    for window in ("recover", "intact"):
        folder = OUT / name / window
        arms = list(KEYS)
        if window == "recover":
            arms += ["range", "within", "floor", "random_labels"]
        cache = permute_cache(m, data, window == "recover", 917412)
        extra = permute_cache(m, transfer, window == "recover", 4312188)
        src = provenance(SOURCES)
        for arm in arms:
            check()
            done = folder / (arm + ".json")
            path = folder / (arm + ".npz")
            if done.exists() and path.exists():
                assert json.loads(done.read_text())["source"] == src
                continue
            f = features(m, name, cache, arm)
            g = features(m, name, extra, arm)
            assert len(f) == 1000 and len(g) == 1024
            measurement = dict(source=src, training=[], seeds=seeds(window, arm),
                               ssdc=ssdc(sum(sim(chunk) for chunk in g.split(64)) / len(g)))
            counts = {k: [] for k in ("frozen", "refit", "frozen_extra", "refit_extra")}
            for seed in seeds(window, arm):
                state, log = train(f[:800], seed, arm == "random_labels")
                measurement["training"].append(log)
                clean_path = folder / f"weights_clean_{seed}.npz"
                if arm == "clean":
                    npwrite(clean_path, **{k: v.cpu().numpy() for k, v in state.items()})
                frozen = load_state(clean_path)
                for kind, fitted in (("frozen", frozen), ("refit", state)):
                    counts[kind].append(score(f[800:], fitted))
                    counts[kind + "_extra"].append(score(g, fitted))
                if arm == "clean":
                    assert np.array_equal(counts["frozen"][-1], counts["refit"][-1])
            npwrite(path, **{k: np.stack(v) for k, v in counts.items()})
            save(done, measurement)
            print(time.ctime(), name, window, arm, "SSDC", round(measurement["ssdc"], 5),
                  {k: (np.mean(v, axis=(0, 1)) / 1.96).round(3).tolist()
                   for k, v in counts.items() if not k.endswith("_extra")}, flush=True)
            del f, g
        del cache, extra
        print("peak MiB", torch.cuda.max_memory_allocated() // (2**20))


if __name__ == "__main__":
    setup()
    for checkpoint in ("small", "base"):
        run(checkpoint)
