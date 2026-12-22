"""Explicit, resumable paper runner. No model or dataset is loaded on import."""

import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import timm
import torch
from experiments.common import load_imagenet
from main.load_models import load_rope
from main.prep_data import prep_data
from PIL import Image

from . import environment
from .attention import (
    ALL,
    BASELINES,
    EDITS,
    EXTENDED,
    LATE,
    MODELS,
    fit_tables,
    intervention,
)
from .protocol import groups, join_folds, read_references, split_folds, summarize
from .shuffle import ssdc11

OFFICIAL = "ILSVRC/imagenet-1k"
SSDC_SOURCE = "benjamin-paine/imagenet-1k-256x256"
FRAME_SHA = "2615e6ecde9816a282b6733daac7e6cc74b2173e24cb74e6c83b4b44cf673361"


def save_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf8",
    )
    tmp.replace(path)


def lock_run(folder, manifest):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "manifest.json"
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            raise RuntimeError(
                "Inputs, source or environment changed. Use a fresh output folder."
            )
    else:
        if any(folder.iterdir()):
            raise RuntimeError("Output directory has untracked files")
        save_json(path, manifest)


def checkpoint(folder, key, compute):
    path = folder / (key + ".npz")
    if not path.exists():
        data = compute()
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(f, **data)
        tmp.replace(path)
    with np.load(path, allow_pickle=False) as saved:
        result = dict(saved)
    if not all(np.isfinite(v).all() for v in result.values()):
        raise ValueError(f"Nonfinite result in {key}")
    return result


def cache(processor, dataset, n):
    source = load_imagenet(
        split="validation", streaming=True, dataset_id=dataset, fallback_id=None
    )
    loader = prep_data(
        source,
        processor,
        "timm",
        corruption_type=None,
        number_images=n,
        batch_size=256,
        half=False,
        num_workers=0,
        shuffle=False,
    )
    batches = [(x.cpu(), y.cpu()) for x, y in loader]
    if [len(x) for x, y in batches] != [min(256, n - i) for i in range(0, n, 256)]:
        raise ValueError("Input stream does not match W8 batch sizes")
    return batches


def digest(tensors):
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def calibration(model, path):
    # frame_data.py writes the training images first. The digest fixes order and membership.
    cfg = timm.data.resolve_model_data_config(model)
    mean = torch.tensor(cfg["mean"])[None, :, None, None]
    std = torch.tensor(cfg["std"])[None, :, None, None]
    with zipfile.ZipFile(path) as z:
        keys = [s for s in z.namelist() if s.endswith(".jpg")][:512]
        for i in range(0, 512, 64):
            pixels = []
            for k in keys[i : i + 64]:
                with Image.open(io.BytesIO(z.read(k))) as im:
                    pixels.append(
                        np.asarray(
                            im.convert("RGB").resize(
                                (224, 224), Image.Resampling.BICUBIC
                            )
                        )
                    )
            x = torch.from_numpy(np.stack(pixels)).permute(0, 3, 1, 2).float() / 255
            yield ((x - mean) / std).to(next(model.parameters()).device)


def classify(model, batches, fold=None, held=None):
    chunks = []
    start = 0
    device = next(model.parameters()).device
    for x, y in batches:
        if fold is not None:
            mask = torch.from_numpy(fold[start : start + len(x)] == held)
            start += len(x)
            x, y = x[mask], y[mask]
            if len(x) == 0:
                continue
        chunks.append(model(x.to(device)).argmax(-1).cpu().eq(y).numpy())
    return np.concatenate(chunks).astype(np.int8)


def validate_anchors(results, anchors, ssdc_ref):
    report = {}
    for key in BASELINES:
        hit = results[key].get("hits")
        check = report[key] = {}
        if hit is not None:
            if hit.shape != anchors[key].shape or not np.isin(hit, [0, 1]).all():
                raise ValueError("Invalid top-1 correctness vector")
            delta = int(hit.sum()) - int(anchors[key].sum())
            check["mismatches"] = int(np.count_nonzero(hit != anchors[key]))
            check["top1_delta_pp"] = 100 * delta / len(hit)
            if abs(delta) * 1000 > len(hit):
                raise AssertionError(f"{key} differs from RB-0 by {delta} net hits")
        if key == "window":
            ref = ssdc_ref["Cref"]
        else:
            ref = ssdc_ref[key]
        np.testing.assert_allclose(
            results[key]["batch"],
            ref["ssdc"][11],
            rtol=0,
            atol=1e-3,
            err_msg=f"{key} RB-0 batch SSDC",
        )
        check["ssdc_delta"] = float(results[key]["batch"] - ref["ssdc"][11])
        check["within_2e_6"] = abs(check["ssdc_delta"]) <= 2e-6
    return report


def build_tables(model, name, training, folder):
    batches = list(training)

    def fit(blocks, intact):
        t = fit_tables(model, name, batches, blocks=blocks, intact=intact)
        return {str(i): t[i].numpy() for i in blocks}

    def restore(file, blocks, intact):
        raw = checkpoint(folder, file, lambda: fit(blocks, intact))
        return {i: torch.from_numpy(raw[str(i)]) for i in blocks}

    return restore("tables", LATE, False), restore("tables_intact", ALL, True)


def evaluate(model, name, acc, spatial, anchors, singles, ssdc_ref, folder, training):
    device = next(model.parameters()).device

    def measure(arm, tables=None):
        with intervention(model, name, arm, tables):
            row = {"hits": classify(model, acc)}
            for rule in ("image", "batch"):
                row[rule] = ssdc11(model, (x.to(device) for x, _ in spatial), rule)
            return row

    rows = {}
    for arm in BASELINES:
        rows[arm] = checkpoint(folder, arm, lambda arm=arm: measure(arm))
    checks = validate_anchors(rows, anchors, ssdc_ref)
    save_json(folder / "anchors.json", checks)
    tables, intact = build_tables(model, name, training, folder)
    for arm in (*EDITS, *EXTENDED):
        rows[arm] = checkpoint(
            folder,
            arm,
            lambda arm=arm: measure(arm, intact if arm == "intact_both" else tables),
        )

    hits = {arm: r["hits"] for arm, r in rows.items()}
    fold = split_folds(len(hits["window"]))
    plans = [groups(anchors["window"], singles, fold, f) for f in range(2)]
    save_json(
        folder / "selection.json",
        {"held_out_fold": fold.tolist(), "heads_by_held_out_fold": plans},
    )
    for label in plans[0]:
        for arm in ("none", "both"):
            parts = []
            for held, plan in enumerate(plans):

                def subset(held=held, arm=arm, heads=plan[label]):
                    with intervention(model, name, arm, tables, heads):
                        return {"hits": classify(model, acc, fold, held)}

                parts.append(
                    checkpoint(folder, f"{label}_{arm}_{held}", subset)["hits"]
                )
            hits[label + "_" + arm] = join_folds(fold, parts)
    summary = summarize(hits)
    summary["anchors"] = checks
    summary["ssdc11"] = {
        arm: {k: float(r[k]) for k in ("image", "batch")} for arm, r in rows.items()
    }
    save_json(folder / "summary.json", summary)
    return summary


@torch.no_grad()
def run(name, rb0, frame, output):
    status = environment.inspect()
    if status["mismatches"]:
        raise RuntimeError(f"Team environment mismatch: {status['mismatches']}")
    with frame.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != FRAME_SHA:
            raise ValueError("Expected the original Phase 1 frame.zip")
    anchors, singles = read_references(rb0, name)
    reference = rb0 / f"w8_partA_{name}.json"
    ssdc_ref = json.loads(reference.read_text())["conditions"]
    model, processor, _ = load_rope(
        model_name=MODELS[name], device="cuda", half=False, input_size=224
    )
    acc = cache(processor, OFFICIAL, 5000)
    spatial = cache(processor, SSDC_SOURCE, 1000)
    src = Path(__file__).resolve().parent
    inputs = [
        *src.glob("*.py"),
        src.parents[1] / "common.py",
        src.parents[2] / "main/load_models.py",
        src.parents[2] / "main/prep_data.py",
        src.parents[2] / "metrics/ssdc.py",
        src / "requirements.txt",
        reference,
        rb0 / f"w8_perimage_{name}.npz",
    ]
    folder = output / name
    lock_run(
        folder,
        {
            "model": MODELS[name],
            "environment": status["loaded"],
            "frame": FRAME_SHA,
            "source_and_refs": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs
            },
            "weights": digest(model.state_dict().values()),
            OFFICIAL: digest(t for batch in acc for t in batch),
            SSDC_SOURCE: digest(t for batch in spatial for t in batch),
        },
    )
    evaluate(
        model,
        name,
        acc,
        spatial,
        anchors,
        singles,
        ssdc_ref,
        folder,
        calibration(model, frame),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    for flag in ("rb0", "frame", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    run(args.model, args.rb0, args.frame, args.output)
