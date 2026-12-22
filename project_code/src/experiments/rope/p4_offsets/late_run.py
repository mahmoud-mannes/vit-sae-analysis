"""Run the held-patch ImageNet test and shuffled input diagnostics on Naver B."""
import argparse
from pathlib import Path

import numpy as np
import timm
import torch
from safetensors.torch import load_file

from . import environment
from .attention import MODELS
from .controls.staged import official_batches, verify
from .late_read import ARMS, SOURCES, TRANSFORMS, Edit, fit_edit, replay, trace, trajectories
from .run import checkpoint, digest, lock_run, save_json
from .shuffle import shuffle_patches
from .slot_swap import MODEL, SLICE, calibration
from .spatial import WEIGHTS, sha

HERE = Path(__file__).parent


def aligned(model, cal, seed):
    """One RNG draw per image, replayed in all arms of each trajectory."""
    buf = {s: [[], [], []] for s in SOURCES}
    for i, batch in enumerate(cal):
        # Intercept a stream of three calls (window, none, intact) for the same batch.
        # Generate indices once using the P4 per-image order and reuse them.
        with shuffle_patches(model, "image", seed + i):
            original = model.patch_embed.proj
            cache = []

            def repeat(module, args, y):
                if not cache:
                    cache.append(y)
                return cache[0]

            with original.register_forward_hook(repeat):
                rope, starts = trajectories(model, batch.cuda())
        for source, (state, expected) in starts.items():
            layers, _ = trace(model, state, rope, expected)
            for dest, z in zip(buf[source], layers):
                dest.append(z)
    return buf


def ridge(train, test):
    """Three ridge classifiers with intercept and a fixed relative penalty."""
    _, n, dim = train.shape
    labels = torch.arange(n, device=train.device)
    targets = (labels, labels // 14, labels % 14)
    y = torch.cat([torch.nn.functional.one_hot(t) for t in targets], 1).double()
    x = train.flatten(0, 1).double()
    center = x.mean(0)
    x -= center
    cov = x.T @ x
    cov.diagonal().add_(1e-3 * cov.trace() / dim)
    rhs = x.view(len(train), n, dim).sum(0).T @ y
    w = torch.linalg.solve(cov, rhs)
    scores = ((test.double() - center) @ w).split((196, 14, 14), -1)
    return torch.stack([(v.argmax(-1) == t).float().mean(1) * 100
                        for v, t in zip(scores, targets)], 1).cpu().numpy()


def fit(model, cal):
    # Two independent shuffles avoid a mechanically zero regression target after
    # subtracting means estimated from the probe training design itself.
    a = aligned(model, cal[:6], 20260908)
    b = aligned(model, cal, 20261008)
    data = {}
    for source in SOURCES:
        for j in range(3):
            key = f"{source}_{9+j}"
            edit = fit_edit(torch.cat(a[source][j]), 4132 + j)
            for attr, value in vars(edit).items():
                data[key + "_" + attr] = value.cpu().numpy()
            features = torch.cat(b[source][j])
            for mode in TRANSFORMS:
                z = edit.apply(features, mode)
                data[key + "_probe_" + mode] = ridge(z[:768], z[768:])
            print("probe", key, "rank", edit.basis.shape[1], flush=True)
    return data


def score(model, batch, edits, perm):
    x, y = (v.cuda() for v in batch)
    rope, starts = trajectories(model, x)
    out = {}
    for source, (state, expected) in starts.items():
        inputs, logits = trace(model, state, rope, expected)
        alternatives = replay(model, state, inputs, edits[source], rope, perm)
        ref = logits.argmax(-1)
        for arm in ("identity", "permute_pairs"):
            delta = (alternatives[arm] - logits).abs().amax(-1)
            if delta.max() > .002:
                raise ValueError((source, arm, float(delta.max())))
            out[source + "_" + arm + "_maxerr"] = delta.cpu().numpy()
            out[source + "_" + arm + "_mismatch"] = alternatives[arm].argmax(-1).ne(ref).cpu().numpy()
        for arm in ARMS:
            out[source + "_" + arm] = alternatives[arm].argmax(-1).eq(y).cpu().numpy().astype('i1')
        out[source + "_original"] = ref.eq(y).cpu().numpy().astype('i1')
    return out


@torch.no_grad()
def run(inputs, results, folder):
    env = environment.inspect()
    if env["mismatches"]:
        raise RuntimeError(env)
    meta = verify(inputs)
    weight, check = WEIGHTS["naver"]
    if sha(inputs / weight) != check:
        raise ValueError("Weight digest mismatch")
    model = timm.create_model(MODELS["naver"], pretrained=False, dynamic_img_size=True)
    model.load_state_dict(load_file(inputs / weight), strict=True)
    model.cuda().eval().requires_grad_(False)
    acc = official_batches(model, inputs)
    if digest(model.state_dict().values()) != MODEL or digest(v for xy in acc for v in xy) != SLICE:
        raise ValueError("Model or test split mismatch")
    cal = calibration(model, inputs)
    anchor = results / "classification/top1.npz"
    slot = results / "means/paired.npz"
    files = [HERE / p for p in ("NATIVE_CLS.md", "late_read.py", "late_run.py", "slot_swap.py",
                                "attention.py", "run.py", "shuffle.py", "controls/staged.py",
                                "controls/stage.py", "spatial.py", "environment.py")]
    lock_run(folder, dict(env=env["loaded"], model=MODEL, inputs=SLICE, cal=digest(cal),
                          data=meta, files={f.name: sha(f) for f in [*files, anchor, slot]}))
    with np.load(anchor) as z:
        refs = dict(zip(z["arms"].tolist(), z["naver"]))
    with np.load(slot) as z:
        refs["patches"] = z["patches"]
    fitted = checkpoint(folder, "calibration", lambda: fit(model, cal))
    edits = {s: [Edit(*(torch.as_tensor(fitted[f"{s}_{j}_{k}"], device="cuda")
                        for k in ("mean", "basis", "random"))) for j in (9, 10, 11)] for s in SOURCES}
    checkpoint(folder, "probes", lambda: {k: v for k, v in fitted.items() if "_probe_" in k})
    save_json(folder / "ranks.json", {s: [e.basis.shape[1] for e in es] for s, es in edits.items()})
    perm = torch.randperm(196, generator=torch.Generator().manual_seed(4132)).cuda()
    chunks, start = [], 0
    for i, batch in enumerate(acc):
        row = checkpoint(folder, f"batch_{i:02}", lambda: score(model, batch, edits, perm))
        end = start + len(batch[0])
        for source in SOURCES:
            np.testing.assert_array_equal(row[source + "_original"], refs[source][start:end])
        chunks.append(row)
        start = end
        print("verified", start, flush=True)
    merged = checkpoint(folder, "paired", lambda: {
        k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]})
    for k, v in merged.items():
        if k.endswith("_mismatch") and v.any():
            raise ValueError(f"{k} changed {v.sum()} predictions")
    print("All prediction controls passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("inputs", "results", "folder"):
        parser.add_argument(k, type=Path)
    run(**vars(parser.parse_args()))
