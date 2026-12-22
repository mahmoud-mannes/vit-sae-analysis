"""P4 Naver B block-8 patch/CLS crossover on the original 5k."""
import argparse
import hashlib
import io
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import timm
import torch
from PIL import Image
from safetensors.torch import load_file

from . import environment
from .attention import MODELS, intervention
from .controls.stage import SHARDS
from .controls.staged import official_batches, verify
from .run import checkpoint, digest, lock_run, save_json
from .spatial import WEIGHTS, sha

HERE = Path(__file__).resolve().parent
SLICE = "80627b6d9a61acf1a0d8737a900f32c51f54962d7b6c25f3906f7f276eb5dc7d"
MODEL = "34d8c0b43e43c878e3c89cd6a69cf51a70da5e5b06625597874adde97b4770fe"


def calibration(model, inputs):
    cfg = timm.data.resolve_model_data_config(model)
    cfg["input_size"] = (3, 224, 224)
    transform = timm.data.create_transform(**cfg, is_training=False)
    seen, images = set(), []
    for filename, expected in SHARDS:
        path = inputs / filename
        if sha(path) != expected:
            raise ValueError(filename)
        for chunk in pq.ParquetFile(path).iter_batches(batch_size=128, columns=["image"]):
            for item in chunk.to_pylist():
                raw = item["image"]["bytes"]
                key = hashlib.sha256(raw).digest()
                if key in seen:
                    raise ValueError("Duplicate input")
                seen.add(key)
                if len(seen) > 5000:
                    with Image.open(io.BytesIO(raw)) as image:
                        images.append(transform(image.convert("RGB")))
                if len(images) == 1024:
                    return torch.stack(images).split(128)
    raise ValueError("Short calibration set")


def forward(model, x, arm):
    saved = []

    def capture(_, args, kwargs):
        saved.append((args[0].clone(), kwargs["rope"]))

    with intervention(model, "naver", arm), model.blocks[9].register_forward_pre_hook(
        capture, with_kwargs=True
    ):
        logits = model(x)
    if len(saved) != 1:
        raise ValueError("Wrong tap")
    return *saved[0], logits.argmax(-1)


def fit(model, batches):
    result = {}
    for name in ("window", "none"):
        halves = []
        for start in (0, 4):
            total = 0
            for x in batches[start:start + 4]:
                z, _, _ = forward(model, x.cuda(), name)
                total = total + z[:, 1:].sum(0, dtype=torch.float64)
            halves.append(total / 512)
        result[name] = torch.stack(halves).cpu().numpy()
    return result


def edits(a, b, shifts, perm):
    """A and B include CLS. Shifts have no CLS row."""
    if a.shape != b.shape or a.shape[1:] != (197, 768) or shifts.shape != (2, 196, 768):
        raise ValueError("Wrong residual or mean shape")
    ca, pa = a[:, :1], a[:, 1:]
    cb, pb = b[:, :1], b[:, 1:]
    d = shifts.mean(0).to(a)
    shared = d.mean(0, keepdim=True)
    means, remainder = pb + d, pa - d
    torch.testing.assert_close((means - pb) + remainder, pa, atol=2e-5, rtol=2e-6)
    for k, cls, patches in (
        ("window", ca, pa), ("none", cb, pb),
        ("means", cb, means), ("remainder", cb, remainder),
        ("patches", cb, pa), ("cls", ca, pb),
        ("means_clean_cls", ca, means), ("remainder_clean_cls", ca, remainder),
        ("permuted_means", cb, pb + d[perm]),
        ("shared", cb, pb + shared), ("slot_only", cb, pb + (d - shared)),
        ("other_image", cb, remainder.roll(1, 0)),
    ):
        yield k, torch.cat((cls, patches), 1)
    for i, half in enumerate(shifts.to(a)):
        yield f"means_{i}", torch.cat((cb, pb + half), 1)
        yield f"remainder_{i}", torch.cat((cb, pa - half), 1)


def suffix(model, z, rope):
    for block in model.blocks[9:]:
        z = block(z, rope=rope)
    return model.forward_head(model.norm(z)).argmax(-1)


def score(model, x, y, shifts, perm):
    x, y = x.cuda(), y.cuda()
    a, rope, ac = forward(model, x, "window")
    b, second, bc = forward(model, x, "none")
    torch.testing.assert_close(second, rope, rtol=0, atol=0)
    results = {}
    for key, z in edits(a, b, shifts, perm):
        pred = suffix(model, z, rope)
        if key in ("window", "none"):
            torch.testing.assert_close(pred, ac if key == "window" else bc, atol=0, rtol=0)
        results[key] = pred.eq(y).cpu().numpy().astype(np.int8)
    return results


@torch.no_grad()
def run(inputs, anchor, output):
    status = environment.inspect()
    if status["mismatches"]:
        raise RuntimeError(status)
    data = verify(inputs)
    filename, expected = WEIGHTS["naver"]
    if sha(inputs / filename) != expected:
        raise ValueError("Wrong checkpoint")
    model = timm.create_model(MODELS["naver"], pretrained=False, dynamic_img_size=True)
    model.load_state_dict(load_file(inputs / filename), strict=True)
    model.cuda().eval()
    if digest(model.state_dict().values()) != MODEL:
        raise ValueError("Backbone mismatch")
    acc = official_batches(model, inputs)
    if digest(t for batch in acc for t in batch) != SLICE:
        raise ValueError("Original 5k mismatch")
    cal = calibration(model, inputs)
    sources = [Path(__file__), HERE / "SLOT_TEST.md", HERE / "attention.py",
               HERE / "controls/stage.py", HERE / "controls/staged.py", HERE / "run.py",
               HERE / "spatial.py", HERE / "environment.py", HERE / "requirements.txt",
               HERE.parents[2] / "main/prep_data.py", anchor]
    lock_run(output, {"env": status["loaded"], "validation": data, "model": MODEL,
                      "test": SLICE, "fit": digest(cal), "fit_indices": [5000, 6024],
                      "files": {f.name: sha(f) for f in sources}})
    with np.load(anchor) as old:
        refs = dict(zip(old["arms"].tolist(), old["naver"]))
    print("verified split, weights and calibration", flush=True)
    means = checkpoint(output, "means", lambda: fit(model, cal))
    shifts = torch.as_tensor(means["window"] - means["none"], device="cuda")
    perm = torch.randperm(196, generator=torch.Generator().manual_seed(4132)).cuda()
    chunks = []
    start = 0
    for i, (x, y) in enumerate(acc):
        row = checkpoint(output, f"batch_{i:02}", lambda: score(model, x, y, shifts, perm))
        for key in ("window", "none"):
            np.testing.assert_array_equal(row[key], refs[key][start:start + len(x)])
        chunks.append(row)
        start += len(y)
        print("paired", start, "of 5000", flush=True)
    if start != 5000:
        raise ValueError("Short result")
    results = checkpoint(output, "paired", lambda: {
        k: np.concatenate([chunk[k] for chunk in chunks]) for k in chunks[0]
    })
    summary = {k: 100 * float(v.mean()) for k, v in results.items()}
    print(summary, flush=True)
    save_json(output / "complete.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("anchor", type=Path)
    p.add_argument("output", type=Path)
    run(**vars(p.parse_args()))
