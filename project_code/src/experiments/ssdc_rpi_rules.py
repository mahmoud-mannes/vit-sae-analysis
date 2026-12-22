"""SSDC at every block with one RPI permutation per batch, and with one per image.

    python project_code/src/experiments/ssdc_rpi_rules.py --models naver deit3 --out OUT
    python project_code/src/experiments/ssdc_rpi_rules.py --models naver small reg1_gap --out OUT --size 320

Same 1,000 images, batches of 256 and seeds as RB-0 and routing_recovery/onset_shuffles.csv,
so the per-batch column reproduces the numbers in the paper. Scores the intact model, the
model without position, and for RoPE models the recovery after rotations are off in blocks 0-5.
"""

import argparse
import csv
import json
import os
import sys
import time
from itertools import islice
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__) + "/.."))

from dense_prediction import MODELS, applied, load_backbone  # noqa: E402
from dense_prediction.backbones import BASELINES  # noqa: E402
from experiments.common import load_imagenet  # noqa: E402
from main.model import predict  # noqa: E402
from main.prep_data import Data  # noqa: E402
from metrics.ssdc import SSDCAccumulator, _register_ssdc_accumulator_hooks  # noqa: E402

SEEDS = (20260908, 20260909, 20260910, 20260911)
RULES = ("batch", "image")
REPACK = "benjamin-paine/imagenet-1k-256x256"
RUNS = Path(__file__).resolve().parents[3] / "results/runs/imagenet1k_val/rope_interventions"
TOLERANCE = 1e-3


def ssdc_curve(backbone, items, rule, seed, batch_size=256, size=224):
    """One float per block. The seed fixes the shuffles exactly as in the RB runs."""
    accumulator = SSDCAccumulator(n_prefix=backbone.n_prefix, spatial_metric="manhattan")
    handles = _register_ssdc_accumulator_hooks(backbone.model, backbone.source, accumulator)
    torch.manual_seed(seed)
    try:
        predict(backbone.model, DataLoader(items, batch_size=batch_size), backbone.source,
                RPI=True, half=False, per_image=rule == "image", interpolate_pos_encoding=size != 224)
    finally:
        for handle in handles:
            handle.remove()
    return [float(accumulator.ssdc(i)) for i in sorted(accumulator.keys())]


def anchors(name, size=224):
    """Published block 11 values: {(condition, rule, seed): SSDC}. At 320 px, RB-7a has three RoPE models."""
    known = {}
    if size != 224:
        path = RUNS / "rb7" / f"rb7a_{name}.json"
        if size == 320 and path.exists():
            saved = json.loads(path.read_text())["ssdc"]
            for condition, arm in (("intact", "baseline"), ("off", "floor"), ("from_6", "Cref")):
                known[condition, "batch", SEEDS[0]] = saved[arm]["ssdc"][11]
        return known
    saved = json.loads((RUNS / "rb6" / f"rb6_{name}.json").read_text())["ssdc"]
    known["intact", "batch", SEEDS[0]] = saved["baseline"]["ssdc"][11]
    known["off", "batch", SEEDS[0]] = saved.get("both_floor", saved["floor"])["ssdc"][11]
    label = {"naver": "base", "small": "small"}.get(name)
    with (RUNS / "routing_recovery" / "onset_shuffles.csv").open() as stream:
        for row in csv.DictReader(stream):
            condition = {"normal": "intact", "off": "off", "from_6": "from_6"}.get(row["arm"])
            if row["model"] == label and condition:
                for rule in RULES:
                    known[condition, rule, int(row["seed"])] = float(row[rule])
    return known


def run(name, images, seeds=SEEDS, size=224):
    start = time.time()
    backbone = load_backbone(name, size=size)
    items = list(Data(images, backbone.processor, backbone.source, half=False))
    curves = {}
    for condition in BASELINES[backbone.family]:
        with applied(backbone, condition):
            curves[condition] = {
                rule: {str(seed): ssdc_curve(backbone, items, rule, seed, size=size) for seed in seeds}
                for rule in RULES
            }
    gaps = {
        "/".join(map(str, key)): curves[key[0]][key[1]][str(key[2])][11] - value
        for key, value in anchors(name, size).items()
        if key[2] in seeds
    }
    return {"model": name, "size": size, "images": len(items), "curves": curves, "gap_to_published": gaps,
            "minutes": round((time.time() - start) / 60, 2)}


def show(record):
    print(f"\n{record['model']} at {record['size']} px, {record['images']} images, {record['minutes']} min. "
          "SSDC at block 11, by seed")
    for condition, rules in record["curves"].items():
        for rule, seeds in rules.items():
            print(f"  {condition:9s} per {rule:5s}", " ".join(f"{curve[11]:7.4f}" for curve in seeds.values()))
    if not record["gap_to_published"]:
        return print("  no published values to compare with", flush=True)
    worst = max(record["gap_to_published"].items(), key=lambda kv: abs(kv[1]))
    count = sum(abs(v) <= TOLERANCE for v in record["gap_to_published"].values())
    total = len(record["gap_to_published"])
    print(f"  {'PASS' if count == total else 'FAIL'} {count}/{total} published values within {TOLERANCE}, "
          f"worst {worst[0]} {worst[1]:+.2e}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--size", type=int, default=224)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    images = None
    for name in args.models:
        path = args.out / (f"{name}.json" if args.size == 224 else f"{name}_{args.size}.json")
        if not path.exists():
            images = images or list(islice(load_imagenet(dataset_id=REPACK, fallback_id=None), 1000))
            path.write_text(json.dumps(run(name, images, size=args.size), indent=1))
        show(json.loads(path.read_text()))
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
