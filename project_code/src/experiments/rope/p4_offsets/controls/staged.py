"""Run the unchanged W8 evaluator on an authorized, locally staged 5k slice."""

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq
import timm
import torch
from datasets import load_dataset
from main.prep_data import prep_data

from .. import environment
from ..protocol import read_references
from ..run import (
    FRAME_SHA,
    OFFICIAL,
    SSDC_SOURCE,
    calibration,
    digest,
    evaluate,
    lock_run,
)
from ..spatial import WEIGHTS, load, sha
from .stage import REVISION, SHARDS


def verify(inputs):
    path = inputs / "official.parquet"
    meta = json.loads((inputs / "official.json").read_text())
    shards = meta["shards"]
    if (
        meta["source"] != OFFICIAL
        or meta["revision"] != REVISION
        or meta["split"] != "validation"
        or meta["sha256"] != sha(path)
        or len(shards) != 2
        or sum(t["rows"] for t in shards) != 5000
        or shards[0]["rows"] != shards[0]["available"]
        or any(
            (s["file"], s["sha256"]) != SHARDS[i] or not 0 < s["rows"] <= s["available"]
            for i, s in enumerate(shards)
        )
        or pq.ParquetFile(path).metadata.num_rows != 5000
    ):
        raise ValueError("Incorrect validation slice or provenance")
    return meta


def official_batches(model, inputs):
    cfg = timm.data.resolve_model_data_config(model)
    cfg["input_size"] = (3, 224, 224)
    processor = timm.data.create_transform(**cfg, is_training=False)
    source = load_dataset(
        "parquet",
        data_files={"validation": str((inputs / "official.parquet").resolve())},
        split="validation",
        streaming=True,
    )
    data = list(
        prep_data(
            source,
            processor,
            "timm",
            number_images=5000,
            batch_size=256,
            half=False,
            num_workers=0,
            shuffle=False,
        )
    )
    if [len(x) for x, y in data] != [256] * 19 + [136] or any(
        y.min() < 0 or y.max() >= 1000 for x, y in data
    ):
        raise ValueError("Invalid label or batch size")
    return data


@torch.no_grad()
def run(name, inputs, rb0, output):
    status = environment.inspect()
    if status["mismatches"]:
        raise RuntimeError(status)
    meta = verify(inputs)
    anchors, singles = read_references(rb0, name)
    reference = rb0 / f"w8_partA_{name}.json"
    refs = json.loads(reference.read_text())["conditions"]
    model, spatial, train = load(inputs, name)
    del train
    acc = official_batches(model, inputs)
    src = Path(__file__).resolve().parent.parent
    paths = [
        *src.glob("*.py"),
        Path(__file__),
        src / "controls/stage.py",
        src.parents[2] / "main/prep_data.py",
        src.parents[2] / "metrics/ssdc.py",
        src / "requirements.txt",
        src / "PAPER.md",
        reference,
        rb0 / f"w8_perimage_{name}.npz",
    ]
    folder = output / name
    lock_run(
        folder,
        {
            "model": name,
            "environment": status["loaded"],
            "frame": FRAME_SHA,
            "validation": meta,
            "source_and_refs": {p.name: sha(p) for p in paths},
            "weights": digest(model.state_dict().values()),
            OFFICIAL: digest(t for batch in acc for t in batch),
            SSDC_SOURCE: digest(spatial),
        },
    )
    print(name, "verified 5,000 official and 1,000 spatial inputs", flush=True)
    result = evaluate(
        model,
        name,
        acc,
        [(x, None) for x in spatial],
        anchors,
        singles,
        refs,
        folder,
        calibration(model, inputs / "frame.zip"),
    )
    print(name, result["decision_6_8"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=WEIGHTS, required=True)
    for k in ("inputs", "rb0", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    args = parser.parse_args()
    run(args.model, args.inputs, args.rb0, args.output)
