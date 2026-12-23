"""Five new random controls and mean-preserving projection at the late CLS reads."""
import argparse
import json
from pathlib import Path

import numpy as np
import timm
import torch
from safetensors.torch import load_file
from timm.layers import apply_rot_embed_cat

from . import environment
from .attention import MODELS, qkv
from .controls.staged import official_batches, verify
from .late_read import SOURCES, Edit, fit_edit, trace, trajectories, update
from .late_run import aligned, ridge
from .run import checkpoint, digest, lock_run, save_json
from .slot_swap import MODEL, SLICE, calibration
from .spatial import WEIGHTS, sha

HERE = Path(__file__).parent
SEEDS = tuple(range(4132, 4150, 3))
REFERENCES = ("identity", "no_phase", "means", "joint", "project", "project_joint",
              "random", "random_joint")


def basis_like(basis, seed):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    z = torch.randn(basis.shape, dtype=torch.float64, generator=gen)
    return torch.linalg.qr(z, mode="reduced").Q.to(basis)


def projected(x, mu, u):
    """Return the PR 13 edit and the corresponding P2 within-slot edit."""
    centered = x - mu
    delta = (centered @ u) @ u.T
    return (centered - delta) + mu.mean(0), x - delta


def fit(model, cal):
    first = aligned(model, cal[:6], 20260908)
    second = aligned(model, cal, 20261008)
    saved = {}
    for source in SOURCES:
        for j in range(3):
            key = f"{source}_{9+j}"
            x = torch.cat(first[source][j])
            edit = fit_edit(x, SEEDS[0] + j)
            mu = edit.mean
            for field, val in vars(edit).items():
                saved[key + "_" + field] = val.cpu().numpy()
            full, within = projected(x, mu, edit.basis)
            torch.testing.assert_close(full, edit.apply(x, "project"), rtol=0, atol=0)
            torch.testing.assert_close(within.mean(0, dtype=torch.float64).float(), mu,
                                       rtol=2e-5, atol=2e-5)
            torch.testing.assert_close(within - (mu - mu.mean(0)), full, rtol=2e-5, atol=2e-5)
            check = torch.cat(second[source][j])
            full, within = projected(check, mu, edit.basis)
            for label, inputs in (("project", full), ("within", within)):
                saved[key + "_probe_" + label] = ridge(inputs[:768], inputs[768:])
            print("fit", key, "rank", edit.basis.shape[1], flush=True)
    return saved


def get_edits(saved, ranks, probes, device):
    edits = {}
    for source in SOURCES:
        edits[source] = []
        for j in range(3):
            key = f"{source}_{9+j}"
            edit = Edit(*(torch.as_tensor(saved[key + "_" + field], device=device)
                          for field in ("mean", "basis", "random")))
            if edit.basis.shape != (768, ranks[source][j]):
                raise ValueError("Rank mismatch")
            np.testing.assert_array_equal(saved[key + "_probe_project"], probes[key + "_probe_project"])
            bases = [basis_like(edit.basis, seed + j) for seed in SEEDS]
            torch.testing.assert_close(bases[0], edit.random, rtol=0, atol=0)
            edits[source].append((edit, bases))
    return edits


def transformed(x, edit, bases):
    yield "raw", x
    yield "means", edit.apply(x, "means")
    for name, u in [("target", edit.basis), *((str(i), b) for i, b in enumerate(bases))]:
        full, within = projected(x, edit.mean, u)
        yield "drop_" + name, full
        yield "keep_" + name, within


def replay(model, start, layers, edits, rope):
    streams = {}
    for j, (block, x, (edit, bases)) in enumerate(zip(model.blocks[9:], layers, edits, strict=True)):
        for key, z in transformed(x, edit, bases):
            _, k, v = qkv(block.attn, z)
            for phase, keys in (("off", k), ("on", apply_rot_embed_cat(k, rope))):
                arm = phase + "_" + key
                prev = streams[arm] if j else start[:, :1]
                streams[arm] = update(block, prev, keys, v)
    return {k: model.forward_head(model.norm(cls)) for k, cls in streams.items()}


def score(model, batch, edits):
    x, labels = (t.cuda() for t in batch)
    rope, starts = trajectories(model, x)
    output = {}
    for s, (state, expected) in starts.items():
        layers, ref = trace(model, state, rope, expected)
        logits = replay(model, state, layers, edits[s], rope)
        torch.testing.assert_close(logits["on_raw"].argmax(-1), ref.argmax(-1), rtol=0, atol=0)
        for arm, pred in logits.items():
            output[s + "_" + arm] = pred.argmax(-1).eq(labels).cpu().numpy().astype("i1")
    return output


def verify_bits(row, anchor, start, end):
    keys = ("on_raw", "off_raw", "on_means", "off_means", "on_drop_target", "off_drop_target",
            "on_drop_0", "off_drop_0")
    for s in SOURCES:
        for new, old in zip(keys, REFERENCES, strict=True):
            np.testing.assert_array_equal(row[s + "_" + new], anchor[s + "_" + old][start:end],
                                          err_msg=f"PR 13 reference mismatch {s} {old}")


@torch.no_grad()
def run(inputs, prior, out):
    env = environment.inspect()
    if env["mismatches"]:
        raise RuntimeError(env)
    meta = verify(inputs)
    file, weight = WEIGHTS["naver"]
    if sha(inputs / file) != weight:
        raise ValueError("Unexpected backbone")
    model = timm.create_model(MODELS["naver"], pretrained=False, dynamic_img_size=True)
    model.load_state_dict(load_file(inputs / file), strict=True)
    model.eval().cuda().requires_grad_(False)
    acc = official_batches(model, inputs)
    cal = calibration(model, inputs)
    old = json.loads((prior / "manifest.json").read_text())
    if (digest(model.state_dict().values()) != MODEL or digest(t for b in acc for t in b) != SLICE
            or digest(cal) != old["cal"] or meta != old["data"]):
        raise ValueError("PR 13 model or data mismatch")
    src = [HERE / f for f in ("SEEDS.md", "seed_run.py", "late_read.py", "late_run.py",
                               "slot_swap.py", "attention.py", "run.py", "shuffle.py",
                               "controls/stage.py", "controls/staged.py", "spatial.py", "environment.py")]
    artifacts = [prior / k for k in ("paired.npz", "probes.npz", "ranks.json", "manifest.json")]
    for f in src:
        if f.name in old["files"] and sha(f) != old["files"][f.name]:
            raise ValueError(f"Original source changed: {f.name}")
    lock_run(out, dict(model=MODEL, inputs=SLICE, calibration=old["cal"], seeds=list(SEEDS),
                       environment=env["loaded"], files={f.name: sha(f) for f in src + artifacts}))
    print("Verified weights, inputs, calibration and original code", flush=True)
    fitted = checkpoint(out, "fit", lambda: fit(model, cal))
    with np.load(prior / "probes.npz") as probes:
        edits = get_edits(fitted, json.loads((prior / "ranks.json").read_text()), probes, "cuda")
    checkpoint(out, "probes", lambda: {k: v for k, v in fitted.items() if "_probe_" in k})
    with np.load(prior / "paired.npz") as z:
        anchor = dict(z)
    chunks, start = [], 0
    for i, batch in enumerate(acc):
        row = checkpoint(out, f"batch_{i:02}", lambda: score(model, batch, edits))
        end = start + len(batch[0])
        verify_bits(row, anchor, start, end)
        chunks.append(row)
        start = end
        print("paired", start, flush=True)
    merged = checkpoint(out, "paired", lambda: {
        k: np.concatenate([row[k] for row in chunks]) for k in chunks[0]})
    verify_bits(merged, anchor, 0, 5000)
    save_json(out / "complete.json", {k: int(v.sum()) for k, v in merged.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "prior", "out"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
