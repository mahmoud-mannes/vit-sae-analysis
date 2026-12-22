"""Independent SSDC and frozen coordinate probes. No top-1 on the repack."""

import argparse
import hashlib
import io
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq
import timm
import torch
from PIL import Image
from safetensors.torch import load_file

from . import environment
from .attention import BASELINES, EDITS, EXTENDED, MODELS, intervention
from .run import (
    FRAME_SHA,
    build_tables,
    calibration,
    checkpoint,
    digest,
    lock_run,
    save_json,
    validate_anchors,
)
from .shuffle import shuffle_patches, ssdc11

WEIGHTS = {
    "naver": (
        "base.safetensors",
        "dceceb74a1201af5006126c87020717d784a9f554b320c12f886402dc43173bc",
    ),
    "small": (
        "small.safetensors",
        "1dd7ee99ea8ce47b882d10473c2ce2e35be5dd2c9e126dd6740559108993d844",
    ),
    "reg1_gap": (
        "reg1_gap.safetensors",
        "80b312781474989302c9ed3e8d603acf91c26cb725ef0cb37252a5d05172c0f3",
    ),
}
VAL_SHA = "399ae54c309fa71f99b6f3c121ad4507ae3103f0205923e6695b6a6bac52c6eb"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(inputs, name):
    file, expected = WEIGHTS[name]
    for key, h in [
        (file, expected),
        ("val.parquet", VAL_SHA),
        ("frame.zip", FRAME_SHA),
    ]:
        if sha(inputs / key) != h:
            raise ValueError("Wrong input: " + key)
    m = timm.create_model(MODELS[name], pretrained=False, dynamic_img_size=True)
    m.load_state_dict(load_file(inputs / file), strict=True)
    m = m.eval().cuda()
    cfg = timm.data.resolve_model_data_config(m)
    cfg["input_size"] = (3, 224, 224)
    transform = timm.data.create_transform(**cfg, is_training=False)
    stream = pq.ParquetFile(inputs / "val.parquet")
    raw = next(stream.iter_batches(batch_size=6872, columns=["image"]))
    seen = set()

    def batches(start, count, size):
        result = []
        for i in range(start, start + count, size):
            rows = raw.slice(i, min(size, start + count - i)).to_pylist()
            images = []
            for row in rows:
                b = row["image"]["bytes"]
                key = hashlib.sha256(b).digest()
                if key in seen:
                    raise ValueError("Duplicate image across coordinate samples")
                seen.add(key)
                with Image.open(io.BytesIO(b)) as im:
                    images.append(transform(im.convert("RGB")))
            result.append(torch.stack(images))
        return result

    return m, batches(0, 1000, 256), batches(6072, 800, 50)


@torch.no_grad()
def features(m, data, seed):
    values = []

    def capture(module, args):
        values.append(args[0][:, 1:].detach())

    with (
        shuffle_patches(m, "image", seed),
        m.blocks[11].attn.register_forward_pre_hook(capture),
    ):
        for x in data:
            m(x.cuda())
    result = torch.cat(values)
    if result.shape[:2] != (sum(map(len, data)), 196):
        raise RuntimeError("Unexpected readout shape")
    return result


@torch.no_grad()
def run(name, inputs, rb0, output):
    from .protocol import SEED

    # Use the already published optimizer, labels and per-task validation rule.
    src = Path(__file__).resolve().parent
    old = src.parent / "routing_recovery"
    sys.path.insert(0, str(old))
    try:
        import coords
    finally:
        sys.path.pop(0)
    status = environment.inspect()
    if status["mismatches"]:
        raise RuntimeError(status)
    model, test, train = load(inputs, name)
    reference = rb0 / f"w8_partA_{name}.json"
    refs = json.loads(reference.read_text())["conditions"]
    folder = output / name
    paths = [
        *src.glob("*.py"),
        src / "PAPER.md",
        old / "coords.py",
        src.parents[2] / "metrics/ssdc.py",
        reference,
    ]
    lock_run(
        folder,
        {
            "name": name,
            "env": status["loaded"],
            "inputs": [FRAME_SHA, VAL_SHA, WEIGHTS[name][1]],
            "test": digest(test),
            "training": digest(train),
            "code": {p.name: sha(p) for p in paths},
        },
    )

    def metrics(arm, tables=None):
        with intervention(model, name, arm, tables):
            return {
                rule: ssdc11(model, (x.cuda() for x in test), rule)
                for rule in ("batch", "image")
            }

    rows = {}
    for arm in BASELINES:
        rows[arm] = checkpoint(folder, arm, lambda arm=arm: metrics(arm))
    checks = validate_anchors(rows, None, refs)
    save_json(folder / "anchors.json", checks)
    print(name, "validated batch anchors", checks, flush=True)
    tables, intact = build_tables(
        model, name, calibration(model, inputs / "frame.zip"), folder
    )

    def fit():
        f = features(model, train, 917412)
        with torch.enable_grad():
            weights, details = coords.train(f, 0)
        save_json(folder / "probe_fit.json", details)
        return {k: v.cpu().numpy() for k, v in weights.items()}

    state = {
        k: torch.from_numpy(v).cuda()
        for k, v in checkpoint(folder, "probe_weights", fit).items()
    }

    def probe(arm, active):
        with intervention(model, name, arm, active):
            return {"counts": coords.score(features(model, test, SEED), state)}

    summary = {}
    for arm in (*BASELINES, *EDITS, *EXTENDED):
        active = intact if arm == "intact_both" else tables
        if arm not in rows:
            rows[arm] = checkpoint(
                folder, arm, lambda arm=arm, active=active: metrics(arm, active)
            )
        counts = checkpoint(
            folder, "probe_" + arm, lambda arm=arm, active=active: probe(arm, active)
        )["counts"]
        if counts.shape != (1000, 3) or counts.max() > 196:
            raise RuntimeError("Invalid probe results")
        row = {rule: float(v) for rule, v in rows[arm].items()}
        row.update(
            dict(zip(("exact", "row", "column"), (100 * counts.mean(0) / 196).tolist()))
        )
        summary[arm] = row
        print(name, arm, {k: round(v, 5) for k, v in row.items()}, flush=True)
    save_json(folder / "spatial.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=MODELS, required=True)
    for k in ("inputs", "rb0", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    args = p.parse_args()
    run(args.model, args.inputs, args.rb0, args.output)
