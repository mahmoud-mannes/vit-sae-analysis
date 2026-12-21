"""Compare the RB-0 batch shuffle to independent shuffles of the very same images."""

import json
import time

import numpy as np
import torch

from recovery_common import ROOT, SEED, check, images, model, provenance, save, setup, sim, ssdc
from dense import npwrite
from onset_eval import all_conditions, rope_condition

# conditions.{baseline,floor,Cref}.ssdc[11] in rb0/w8_partA_{naver,small}.json
REFERENCE = {
    "base": {"normal": 0.4551479935, "off": 0.0223978734, "from_6": 0.3296628991},
    "small": {"normal": 0.4092291819, "off": 0.0149168458, "from_6": 0.2442165816},
}
SOURCES = [
    "recovery_common.py",
    "env.sh",
    "dense.py",
    "fetch.py",
    "intervene.py",
    "rb7_eval.py",
    "onset_design.py",
    "onset_eval.py",
    "onset_shuffle.py",
    "ONSET_SHUFFLE.md",
    "results/inputs.json",
    "results/data_0_1000_256.json",
]


def shuffle(m, data, seed, shared):
    gen = torch.Generator().manual_seed(seed)
    torch.empty((), dtype=torch.int64).random_(generator=gen)
    cache = []
    for x, _ in data:
        patches = m.patch_embed(x.cuda())
        n = 1 if shared else len(x)
        orders = torch.stack(
            [torch.randperm(196, generator=gen) for _ in range(n)]
        ).cuda()
        idx = orders[..., None].expand(len(x), -1, patches.shape[-1])
        tokens = patches.flatten(1, 2).gather(1, idx).reshape_as(patches)
        z, rope = m._pos_embed(tokens)
        cache.append((m.norm_pre(z), rope))
    return cache


def similarity(m, cache):
    matrices = []
    for z, rope in cache:
        for block in m.blocks[:11]:
            z = block(z, rope=rope)
        matrices.append(sim(m.blocks[11].norm1(z)))
    return (sum(matrices) / 1000)[1:, 1:]


@torch.no_grad()
def run(name):
    m, tf = model(name)
    data = images(tf, 0, 1000, 256)
    assert [len(x) for x, _ in data] == [256, 256, 256, 232]
    out = ROOT / "onset_shuffle" / name
    src = provenance(SOURCES)
    if (out / "sources.json").exists():
        assert json.loads((out / "sources.json").read_text()) == src
    save(out / "sources.json", src)
    tri = np.triu_indices(196, 1)
    for seed in range(SEED, SEED + 4):
        for rule in ("batch", "image"):
            cache = shuffle(m, data, seed, rule == "batch")
            for key, _, _ in all_conditions():
                if seed != SEED and key not in ("normal", "off", "from_5", "from_6"):
                    continue
                path = out / f"{rule}_{seed}_{key}.npz"
                if path.exists():
                    continue
                check()
                with rope_condition(m, name, key):
                    mat = similarity(m, cache)
                value = ssdc(mat)
                if rule == "batch" and seed == SEED and key in REFERENCE[name]:
                    assert abs(value - REFERENCE[name][key]) < 1e-4, (name, key, value)
                npwrite(path, ssdc=value, similarity=mat.numpy()[tri])
                print(time.ctime(), name, rule, seed, key, round(value, 6), flush=True)
            del cache


if __name__ == "__main__":
    setup()
    for checkpoint in ("base", "small"):
        run(checkpoint)
