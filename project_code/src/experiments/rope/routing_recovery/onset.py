"""Measure RoPE onset under an unchanged segmentation readout. See ONSET.md."""

import json
import time
from contextlib import ExitStack, contextmanager

import numpy as np
import torch

import coords
import dense
import intervene
import onset_data
import pets
from recovery_common import (
    ROOT,
    TOP,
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
from onset_design import ALL, conditions

SOURCES = [
    "recovery_common.py",
    "coords.py",
    "dense.py",
    "env.sh",
    "fetch.py",
    "intervene.py",
    "onset.py",
    "onset_data.py",
    "onset_design.py",
    "ONSET.md",
    "pets.py",
    "routes.py",
    "results/onset_pets.json",
    "results/inputs.json",
]
PETS_SHA = "fb87a947a3af6521c80b5fb52576863cb9735664cb006a05d81c8f159d0082fb"


def disable_rope(module, args, kwargs):
    assert kwargs["rope"] is not None
    return args, {**kwargs, "rope": None}


@contextmanager
def schedule(m, name, active, mode):
    """Leave normal blocks alone and capture exactly the original dense tap."""
    with ExitStack() as stack:
        for i, block in enumerate(m.blocks):
            if i not in active:
                stack.enter_context(
                    block.register_forward_pre_hook(disable_rope, with_kwargs=True)
                )
        if mode is not None:
            assert set(TOP[name]).issubset(active)
            stack.enter_context(intervene.edit(m, TOP[name], mode))
        features = []

        def capture(module, args, out):
            features.append(out[:, 1:])

        stack.enter_context(m.blocks[11].norm1.register_forward_hook(capture))

        def forward(x):
            logits = m(x.cuda())
            assert len(features) == 1
            return features.pop(), logits

        yield forward


def validate(m, name, x):
    # Audit which attention modules actually received phases in the native call.
    trace = {}
    for key, active, mode in conditions():
        if mode is not None:
            continue
        seen = []

        def observe(module, args, kwargs, seen=seen):
            seen.append(kwargs["rope"] is not None)

        with ExitStack() as stack:
            for block in m.blocks:
                stack.enter_context(
                    block.attn.register_forward_pre_hook(observe, with_kwargs=True)
                )
            with schedule(m, name, active, None) as forward:
                f, logits = forward(x)
        assert seen == [i in active for i in ALL]
        trace[key] = [i for i in ALL if seen[i]]
        if key in ("normal", "from_6"):
            z, r = embed(m, x)
            mid = intervene.early(m, z, r, key == "from_6")
            assert torch.equal(f, intervene.late(m, mid, r, True))
            assert torch.equal(logits, intervene.late(m, mid, r))
            if key == "normal":
                assert torch.equal(m(x.cuda()), logits)
        if key == "off":
            floor = f
        if key == "from_11":
            assert torch.equal(f, floor)
    return trace


def normal_probe(m, tf, folder):
    path = folder / "probe.npz"
    if not path.exists():
        batches = images(tf, 6072, 800, 50)
        cache = coords.permute_cache(m, batches, False, 917412)
        f = torch.cat([intervene.late(m, z, r, True) for z, r in cache])
        with torch.enable_grad():
            weights, log = coords.train(f, 0)
        save(folder / "probe.json", log)
        dense.npwrite(path, **{k: v.cpu().numpy() for k, v in weights.items()})
    return coords.load_state(path)


def shuffle_hook():
    """Permute projected patches anew for each image, repeating across schedules."""
    rng = torch.Generator().manual_seed(781599)

    def shuffle(module, args, patches):
        perm = torch.stack(
            [torch.randperm(196, generator=rng) for _ in range(len(patches))]
        ).cuda()
        idx = perm[..., None].expand(-1, -1, patches.shape[-1])
        return patches.flatten(1, 2).gather(1, idx).reshape_as(patches)

    return shuffle


def evaluate(m, name, active, mode, test, w, b, imagenet, shuffled, probe):
    confusion, correct, matrices, scores = [], [], [], []
    with schedule(m, name, active, mode) as forward:
        for x, y in test:
            f, _ = forward(x)
            confusion.append(dense.counts(f, w, b, y).sum(1))
        for x, y in imagenet:
            _, logits = forward(x)
            correct.append(logits.argmax(-1).cpu() == y)
        with m.patch_embed.register_forward_hook(shuffle_hook()):
            for x, _ in shuffled:
                f, _ = forward(x)
                matrices.append(sim(f))
                scores.append(coords.score(f, probe))
    cm = torch.cat(confusion).cpu().numpy()
    assert cm.shape == (3669, 4) and (cm.sum(1) <= 224**2).all()
    quarters = [ssdc(sum(matrices[i : i + 4]) / 256) for i in range(0, 16, 4)]
    return {
        "cm": cm.astype("uint16"),
        "correct": torch.cat(correct).numpy(),
        "ssdc": ssdc(sum(matrices) / 1024),
        "quarters": np.array(quarters),
        "probe": np.concatenate(scores),
    }


@torch.no_grad()
def run(name):
    check()
    folder = ROOT / "onset" / name
    src = provenance(SOURCES)
    frozen = folder / "sources.json"
    if frozen.exists():
        assert json.loads(frozen.read_text()) == src
    save(frozen, src)
    m, tf = model(name)
    w, b = dense.fit(m, folder)
    probe = normal_probe(m, tf, folder)
    test = list(dense.dataset(m, "test", 224))
    save(folder / "active_blocks.json", validate(m, name, test[0][0][:8]))
    imagenet = images(tf, 7072, 1024, 64)
    shuffled = images(tf, 8096, 1024, 64)
    for key, active, mode in conditions():
        check()
        path = folder / f"{key}.npz"
        if path.exists():
            continue
        values = evaluate(m, name, active, mode, test, w, b, imagenet, shuffled, probe)
        dense.npwrite(path, **values)
        print(
            time.ctime(),
            name,
            key,
            "mIoU",
            round(dense.score(values["cm"][:, None]), 4),
            "SSDC",
            round(values["ssdc"], 5),
            "top1",
            round(100 * values["correct"].mean(), 3),
            "probes",
            (values["probe"].mean(0) / 1.96).round(3).tolist(),
            flush=True,
        )
    print(name, "peak GPU MiB", torch.cuda.max_memory_allocated() // (2**20))


if __name__ == "__main__":
    setup()
    pets.manifest, pets.out = onset_data.MANIFEST, onset_data.ARCHIVE
    record = json.loads(pets.manifest.read_text())
    assert onset_data.digest(pets.out) == record["sha256"] == PETS_SHA
    assert record["jpeg_overlap"] == 0 and record["unique_test"] == 3669
    for checkpoint in ("base", "small"):
        run(checkpoint)
