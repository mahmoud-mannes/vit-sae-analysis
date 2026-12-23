"""Train the frozen heads and score the baseline conditions of one or more models.

    python -m dense_prediction.run_baselines --models naver small --out OUT
    python -m dense_prediction.run_baselines --models naver small --out OUT --size 448
    python -m dense_prediction.run_baselines --models naver small --out OUT --refit from_6

Writes OUT/heads/<model>.npz, OUT/outputs/<model>.npz (per-image arrays) and OUT/<model>.json, with
_<size> after the model name for sizes other than 224. Finished models are skipped, so a stopped run
can be started again with the same command.

At 320 and 448 px the frozen 224 px heads from the repo are scored too, on the same features. They
answer the extrapolation question: does everything learned at 224 px still work on a larger grid?

--refit trains and tests every head under one condition instead, and writes OUT/<model>_refit_<condition>.json.
"""

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import timm
import torch
import transformers

from . import pets
from .backbones import BASELINES, MODELS, load_backbone
from .suite import NO_MOVEMENT, TASKS, compare, fit_heads, load_heads, per_image, predict, summarise

# Frozen-head mIoU on the 3,669 test images from the P4 runs (A100, torch 2.7).
P4_MIOU = {
    "naver": {"intact": 92.9959671, "off": 75.0951852, "from_6": 91.5707583},
    "small": {"intact": 89.0881024, "off": 68.6726567, "from_6": 80.1320222},
}
MIOU_TOLERANCE = 0.1
USABLE_TRACKING = 25.0  # percent of the true move


def environment():
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cudnn": torch.backends.cudnn.version(),
        "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
        "timm": timm.__version__,
        "transformers": transformers.__version__,
        "numpy": np.__version__,
    }


def checks(name, results, outputs, heads, refit, replay):
    """The gates written in README.md before the first run. Each is (passed, detail)."""
    gates = {}
    for condition, anchor in P4_MIOU.get(name, {}).items() if refit else ():
        score = results[condition]["segmentation"]["miou"][0]
        gates[f"P4 mIoU, {condition}"] = (abs(score - anchor) <= MIOU_TOLERANCE, f"{score:.4f} vs {anchor:.4f}")
    for condition, used in (("off", heads), ("off_refit", refit)) if refit else (("off", heads),):
        values = per_image("placement", outputs[condition]["placement"], used)
        largest = max(np.abs(v).max() for k, v in values.items() if k.startswith(("tracking", "leak")))
        gates[f"no movement, {condition}"] = (bool(largest < NO_MOVEMENT), f"largest {largest:.2e}% of the shift")
    gates["backbone unchanged after every condition"] = (replay, "features replayed bit for bit")
    return gates


def usable(results):
    """Which intact readouts are good enough to interpret, by the rule in README.md."""
    box, moves = results["intact"]["box_centre"], results["intact"]["placement"]
    flags = {}
    for key, (value, error) in {**box, **moves}.items():
        kind, _, rest = key.partition("_")
        if kind == "gain":
            flags[f"box_centre {rest}"] = value > 3 * error
        if kind == "tracking":
            flags[f"placement {rest}"] = value >= USABLE_TRACKING and value > 3 * error
    return flags


def label(name, size):
    return name if size == pets.SIZE else f"{name}_{size}"


def run(name, data, out, batch_size=64, limit=None, carried=None):
    """carried: the 224 px heads, for a run at another size. The refit diagnostic is 224 px only."""
    start = time.time()
    backbone = load_backbone(name)
    sample = backbone.normalise(data.images[data.rows("test", 8)])
    with torch.no_grad():
        reference = backbone.features(sample)
    heads = fit_heads(backbone, data, batch_size=batch_size)
    heads.save(out / "heads" / f"{label(name, data.size)}.npz")
    used, scored = {"own": heads, **({"224": carried} if carried else {})}, {}
    for condition in BASELINES[backbone.family]:
        found = predict(backbone, data, list(used.values()), TASKS, condition, limit, batch_size)
        for kind, output in zip(used, found):
            scored.setdefault(kind, {})[condition] = output
    summaries = {
        kind: {c: {t: summarise(t, o, used[kind]) for t, o in tasks.items()} for c, tasks in conditions.items()}
        for kind, conditions in scored.items()
    }
    costs = {
        kind: {c: {t: compare(t, conditions["intact"][t], conditions[c][t], used[kind]) for t in TASKS}
               for c in conditions if c != "intact"}
        for kind, conditions in scored.items()
    }
    outputs, results, refit = scored["own"], summaries["own"], None
    if data.size == pets.SIZE:
        # Refit diagnostic, coordinate tasks only: is position gone, or can the frozen head not find it?
        refit = fit_heads(backbone, data, "off", batch_size)
        outputs["off_refit"] = predict(backbone, data, refit, TASKS[1:], "off", limit, batch_size)
        results["off_refit"] = {t: summarise(t, o, refit) for t, o in outputs["off_refit"].items()}
    with torch.no_grad():
        replay = torch.equal(backbone.features(sample), reference)

    record = {
        "model": name,
        "checkpoint": MODELS[name][0],
        "family": backbone.family,
        "size": data.size,
        "heads": heads.digest(),
        "penalties": {t: getattr(heads, f"{t}_penalty").tolist() for t in TASKS[1:]},
        "results": results,
        "cost": costs["own"],
        "usable": usable(results),
        "gates": checks(name, results, outputs, heads, refit, replay),
        "images": {t: len(o["rows"]) for t, o in outputs["intact"].items()},
        "minutes": round((time.time() - start) / 60, 2),
        "environment": environment(),
    }
    if carried:
        record["heads_224"] = {"digest": carried.digest(), "results": summaries["224"], "cost": costs["224"],
                               "usable": usable(summaries["224"])}
    (out / "outputs").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "outputs" / f"{label(name, data.size)}.npz",
        **{
            ("" if kind == "own" else "heads_224/") + f"{c}/{t}/{k}":
                v.astype(np.float32) if v.dtype == np.float64 else v.astype(np.int32) if v.dtype == np.int64 else v
            for kind, conditions in scored.items()
            for c, tasks in conditions.items()
            for t, o in tasks.items()
            for k, v in o.items()
        },
    )
    (out / f"{label(name, data.size)}.json").write_text(json.dumps(record, indent=1))
    return record


def refit(name, data, out, condition, batch_size=64, limit=None):
    """Heads trained and tested under one condition: what a linear head can still find in the edited model."""
    start = time.time()
    backbone = load_backbone(name)
    heads = fit_heads(backbone, data, condition, batch_size)
    output = predict(backbone, data, heads, TASKS, condition, limit, batch_size)
    record = {"model": name, "checkpoint": MODELS[name][0], "family": backbone.family, "size": data.size,
              "condition": condition, "heads": heads.digest(),
              "results": {f"{condition}_refit": {t: summarise(t, o, heads) for t, o in output.items()}},
              "usable": {}, "gates": {}, "minutes": round((time.time() - start) / 60, 2), "environment": environment()}
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{label(name, data.size)}_refit_{condition}.json").write_text(json.dumps(record, indent=1))


def show(record):
    print(f"\n{record['model']} ({record['family']}) at {record['size']} px, {record['minutes']} min, "
          f"heads {record['heads']}")
    rows = dict(record["results"])
    rows.update({f"{c}, 224 heads": tasks for c, tasks in record.get("heads_224", {}).get("results", {}).items()})
    for condition, tasks in rows.items():
        cells = []
        if "segmentation" in tasks:
            cells.append(f"mIoU {tasks['segmentation']['miou'][0]:6.2f}")
        cells += [
            f"{label} y/x {tasks[task][f'{kind}_pooled_y'][0]:6.1f} {tasks[task][f'{kind}_pooled_x'][0]:6.1f}"
            for label, task, kind in (
                ("box error", "box_centre", "error"),
                ("tracking", "placement", "tracking"),
                ("side", "placement", "side"),
            )
        ]
        print(f"  {condition:{max(map(len, rows))}s}", " | ".join(cells))
    print("  not usable:", [k for k, ok in record["usable"].items() if not ok] or "none")
    for gate, (passed, detail) in record["gates"].items():
        print("  PASS" if passed else "  FAIL", gate, "-", detail, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=None, help="prepared Pets folder, or $DENSE_DATA")
    parser.add_argument("--size", type=int, choices=sorted(pets.LAYOUTS), default=pets.SIZE)
    parser.add_argument("--refit", choices=("off", "from_6"), help="train and test the heads under this condition")
    parser.add_argument("--batch-size", type=int, default=None, help="default 64 at 224 px, fewer at larger sizes")
    args = parser.parse_args()
    torch.backends.cudnn.deterministic = True
    data = pets.load(args.data, args.size)
    batch_size = args.batch_size or 64 * pets.SIZE**2 // args.size**2
    for name in args.models:
        path = args.out / f"{label(name, args.size)}{f'_refit_{args.refit}' if args.refit else ''}.json"
        if args.refit and not path.exists():
            refit(name, data, args.out, args.refit, batch_size)
        elif not path.exists():
            carried = None if args.size == pets.SIZE else load_heads(name)
            run(name, data, args.out, batch_size, carried=carried)
        show(json.loads(path.read_text()))
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
