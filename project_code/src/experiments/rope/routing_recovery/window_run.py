"""Run the two-axis tests specified in WINDOW.md. Run from the source copy."""

import itertools
import json
from pathlib import Path

import coords
import dense
import intervene
import numpy as np
import onset
import onset_data
import onset_shuffle
import pets
import torch
from recovery_common import (
    ROOT,
    SEED,
    check,
    embed,
    images,
    model,
    provenance,
    save,
    setup,
    sim,
    ssdc,
)
from window_edit import ARMS, BLOCKS, window


def cache(m, data, intact=False):
    result = []
    for x, y in data:
        z, r = embed(m, x)
        result.append((intervene.early(m, z, r, not intact), r, y))
    return result


def features(m, z, r):
    for block in m.blocks[6:11]:
        z = block(z, rope=r)
    return z, m.blocks[11].norm1(z)[:, 1:]


def counts(m, data, readout):
    return (
        torch.cat(
            [dense.counts(features(m, z, r)[1], *readout, y).sum(1) for z, r, y in data]
        )
        .cpu()
        .numpy()
        .astype("uint16")
    )


def head_sets(m, name, readout, out):
    # Rank by the effect of losing M alone on 384 training images.
    data = cache(m, itertools.islice(dense.dataset(m, "train", 224), 6))
    n = m.blocks[6].attn.num_heads
    pairs = [(b, h) for b in BLOCKS for h in range(n)]
    raw = {"reference": counts(m, data, readout)}
    for b, h in pairs:
        with window(m, name, "gr", [(b, h)]):
            raw[f"b{b}h{h}"] = counts(m, data, readout)
    dense.npwrite(out / "training.npz", **raw)
    task = sorted(pairs, key=lambda bh: dense.score(raw[f"b{bh[0]}h{bh[1]}"][:, None]))
    spatial = [
        tuple(p) for p in json.loads(Path("window_ranks.json").read_text())[name]
    ]
    assert sorted(spatial) == pairs
    groups = {f"block{b}": [(b, h) for h in range(n)] for b in BLOCKS}
    for kind, order in (("task", task), ("spatial", spatial)):
        for k in (n // 2, n, n + n // 2):
            groups[f"{kind}{k}"] = order[:k]
    rng = np.random.default_rng(77183)
    for i in range(8):
        groups[f"random{i}"] = [
            (b, int(h))
            for b in BLOCKS
            for h in rng.choice(n, sum(x == b for x, _ in task[:n]), replace=False)
        ]
    groups["rb7"] = "rb7"
    save(out / "groups.json", groups)
    return groups


def evaluate(m, data, original, refit, full):
    cm, alt = [], []
    for z, r, y in data:
        f = features(m, z, r)[1]
        cm.append(dense.counts(f, *original, y).sum(1))
        if refit is not None:
            alt.append(dense.counts(f, *refit, y).sum(1))
    values = {"cm": torch.cat(cm).cpu().numpy().astype("uint16")}
    if alt:
        values["refit"] = torch.cat(alt).cpu().numpy().astype("uint16")
    correct = []
    classified, shuffled, rb0, probe = full
    for z, r, y in classified:
        last, _ = features(m, z, r)
        logits = m.forward_head(m.norm(m.blocks[11](last, rope=r)))
        correct.append(logits.argmax(-1).cpu() == y)
    values["correct"] = torch.cat(correct).numpy()
    scores, matrices = [], []
    for z, r in shuffled:
        f = features(m, z, r)[1]
        scores.append(coords.score(f, probe))
        matrices.append(sim(f))
    values["probe"] = np.concatenate(scores)
    values["ssdc"] = ssdc(sum(matrices) / 1024)
    # Keep the batch-shared permutations and batch order of RB-0.
    total = sum(sim(features(m, z, r)[1]) for z, r in rb0)
    values["rb0"] = ssdc(total / 1000)
    return values


def conditions(groups):
    for a in ("mgr", "off", "m", "gr", "g", "mr", "r", "mg"):
        yield a, a, None, False
    for a in ("mgr", "off", "gr", "mr", "mg"):
        yield "intact_" + a, a, None, True
    for key, group in groups.items():
        for a in ("gr",) if key.startswith("random") else ("gr", "off"):
            yield key + "_" + a, a, group, False


@torch.no_grad()
def run(name):
    out = ROOT / "window" / name
    src = provenance(
        [
            *onset.SOURCES,
            "onset_shuffle.py",
            "rb7_eval.py",
            "onset_eval.py",
            "window_run.py",
            "window_edit.py",
            "window_ranks.json",
            "WINDOW.md",
            "results/environment.json",
        ]
    )
    frozen = out / "sources.json"
    if frozen.exists():
        assert json.loads(frozen.read_text()) == src
    save(frozen, src)
    m, tf = model(name)
    readout = dense.fit(m, out)
    probe = onset.normal_probe(m, tf, out)
    groups = head_sets(m, name, readout, out)
    test = list(dense.dataset(m, "test", 224))
    im = images(tf, 7072, 1024, 64)
    sh = images(tf, 8096, 1024, 64)
    rb = images(tf, 0, 1000, 256)
    # Keep one copy of the cached states on the GPU. The adapter sets the
    # early schedule for the uncached readout fit; cache() uses the same rule.
    for intact in (False, True):
        todo = [
            row
            for row in conditions(groups)
            if row[-1] == intact and not (out / (row[0] + ".npz")).exists()
        ]
        if not todo:
            continue
        data = cache(m, test, intact)
        classified = cache(m, im, intact)
        shuffled = coords.permute_cache(m, sh, not intact, 781599)
        rb0 = [
            (intervene.early(m, z, r, not intact), r)
            for z, r in onset_shuffle.shuffle(m, rb, SEED, True)
        ]
        for key, a, group, _ in todo:
            check()
            with window(m, name, a, group, early_on=intact):
                fitted = dense.fit(m, out / "fit" / a) if key in ARMS else None
                vals = evaluate(
                    m, data, readout, fitted, (classified, shuffled, rb0, probe)
                )
                assert vals["cm"].shape == (3669, 4) and vals["correct"].shape == (
                    1024,
                )
                assert vals["probe"].shape == (1024, 3)
                dense.npwrite(out / (key + ".npz"), **vals)
                print(
                    name,
                    key,
                    "miou",
                    round(dense.score(vals["cm"][:, None]), 4),
                    "acc",
                    round(vals["correct"].mean() * 100, 3),
                    "rb0",
                    round(vals["rb0"], 5),
                    "refit",
                    round(dense.score(vals["refit"][:, None]), 4) if fitted else "-",
                    flush=True,
                )
        del data, classified, shuffled, rb0
    print(name, "peak MiB", torch.cuda.max_memory_allocated() // 2**20)


if __name__ == "__main__":
    setup()
    pets.manifest, pets.out = onset_data.MANIFEST, onset_data.ARCHIVE
    assert onset_data.digest(pets.out) == onset.PETS_SHA
    for name in ("base", "small"):
        run(name)
