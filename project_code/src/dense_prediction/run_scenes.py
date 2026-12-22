"""Train the frozen ADE20K heads and score the baseline conditions of one or more models.

    python -m dense_prediction.run_scenes --models naver dino --out OUT
    python -m dense_prediction.run_scenes --models naver dino --out OUT --size 448
    python -m dense_prediction.run_scenes --models naver small --out OUT --refit from_6

Writes the same three files per model as run_baselines, under scenes/ in OUT. At other sizes the
frozen 224 px head from the repo is scored too, on the same features.

--refit trains and tests the head under one condition and writes <model>_refit_<condition>.json.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import scenes
from .backbones import BASELINES, MODELS, load_backbone
from .run_baselines import environment, label


def run(name, data, out, batch_size=64, limit=None, carried=None):
    start = time.time()
    backbone = load_backbone(name)
    sample = backbone.normalise(data.images["val"][:8])
    with torch.no_grad():
        reference = backbone.features(sample)
    head = scenes.fit_head(backbone, data, batch_size=batch_size)
    head.save(out / "heads" / scenes.head_name(name, data.size))
    used, outputs = {"own": head, **({"224": carried} if carried else {})}, {}
    for condition in BASELINES[backbone.family]:
        found = scenes.predict(backbone, data, [*used.values()], condition, limit, batch_size)
        outputs.update({(kind, condition): output for kind, output in zip(used, found)})
    if data.size == 224:
        # Refit diagnostic: what a head can do when it is trained without position.
        refit = scenes.fit_head(backbone, data, "off", batch_size)
        outputs["own", "off_refit"] = scenes.predict(backbone, data, refit, "off", limit, batch_size)
    with torch.no_grad():
        replay = torch.equal(backbone.features(sample), reference)
    record = {
        "model": name,
        "checkpoint": MODELS[name][0],
        "family": backbone.family,
        "size": data.size,
        "results": {f"{kind}/{c}": scenes.summarise(o) for (kind, c), o in outputs.items()},
        "cost": {f"{kind}/{c}": scenes.compare(outputs[kind, "intact"], o)
                 for (kind, c), o in outputs.items() if c != "intact"},
        "class_iou": {f"{kind}/{c}": scenes.class_iou(o["counts"].sum(0)).round(3).tolist()
                      for (kind, c), o in outputs.items()},
        "images": {part: len(images) for part, images in data.images.items()},
        "backbone_unchanged": replay,
        "minutes": round((time.time() - start) / 60, 2),
        "environment": environment(),
    }
    (out / "outputs").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "outputs" / scenes.head_name(name, data.size),
                        **{f"{kind}/{c}": o["counts"] for (kind, c), o in outputs.items()})
    (out / f"{label(name, data.size)}.json").write_text(json.dumps(record))


def refit(name, data, out, condition, batch_size=64, limit=None):
    """A head trained and tested under one condition: what a linear head can still find in the edited model."""
    start = time.time()
    backbone = load_backbone(name)
    sample = backbone.normalise(data.images["val"][:8])
    with torch.no_grad():
        reference = backbone.features(sample)
    head = scenes.fit_head(backbone, data, condition, batch_size)
    output = scenes.predict(backbone, data, head, condition, limit, batch_size)
    with torch.no_grad():
        replay = torch.equal(backbone.features(sample), reference)
    stem = f"{label(name, data.size)}_refit_{condition}"
    record = {"model": name, "checkpoint": MODELS[name][0], "family": backbone.family, "size": data.size,
              "condition": condition, "results": {f"{condition}_refit": scenes.summarise(output)},
              "class_iou": {f"{condition}_refit": scenes.class_iou(output["counts"].sum(0)).round(3).tolist()},
              "backbone_unchanged": replay, "minutes": round((time.time() - start) / 60, 2),
              "environment": environment()}
    (out / "outputs").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "outputs" / f"{stem}.npz", **{f"{condition}_refit": output["counts"]})
    (out / f"{stem}.json").write_text(json.dumps(record))


def show(record):
    print(f"\n{record['model']} ({record['family']}) at {record['size']} px, {record['minutes']} min")
    for key, metrics in record["results"].items():
        cells = " | ".join(f"{name} {value:6.2f} +- {error:.2f}" for name, (value, error) in metrics.items())
        print(f"  {key:14s} {cells}")
    verdict = "PASS" if record["backbone_unchanged"] else "FAIL"
    print(f"  {verdict} backbone unchanged after every condition", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=None, help="prepared ADE20K folder, or $ADE_DATA")
    parser.add_argument("--size", type=int, choices=(224, 320, 448), default=224)
    parser.add_argument("--refit", choices=("off", "from_6"), help="train and test the head under this condition")
    parser.add_argument("--batch-size", type=int, default=None, help="default 64 at 224 px, fewer at larger sizes")
    args = parser.parse_args()
    torch.backends.cudnn.deterministic = True
    out = args.out / "scenes"
    data = scenes.load(args.data, args.size)
    for name in args.models:
        path = out / f"{label(name, args.size)}{f'_refit_{args.refit}' if args.refit else ''}.json"
        batch_size = args.batch_size or 64 * 224**2 // args.size**2
        if args.refit and not path.exists():
            refit(name, data, out, args.refit, batch_size)
        elif not path.exists():
            carried = None if args.size == 224 else scenes.load_head(name)
            run(name, data, out, batch_size, carried=carried)
        show(json.loads(path.read_text()))
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
