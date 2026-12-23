"""Change only how the rotations scale with the input, inside one model at 448 px.

    python -m dense_prediction.run_scaling --models naver small reg1_gap --out OUT
    python -m dense_prediction.run_scaling --models naver small reg1_gap --out OUT --top1

Every arm is scored with three heads on the same features: the frozen 224 px heads, the frozen 448 px
heads, and new heads trained at 448 px on the rescaled model. README.md has the design and the reading
rule. Writes OUT/<model>_scaling_448.json, OUT/heads/<model>_scaling_448.npz and OUT/outputs/, and with
--top1 OUT/<model>_scaling_top1_448.json. Finished models are skipped.
"""

import argparse
import json
import time
from contextlib import contextmanager
from itertools import islice
from pathlib import Path

import numpy as np
import torch

from . import pets
from .backbones import CONDITIONS, MODELS, load_backbone, rope_rescaled
from .run_baselines import environment
from .suite import HEADS, NO_MOVEMENT, READOUTS, TASKS, compare, fit_heads, load_heads, per_image, predict, summarise

SIZE = 448
NAVER = ("naver", "small")  # count in patches; reg1_gap is read on its own
SHARE = 2 / 3  # of the 224 px tracking, on both axes
ANCHOR_TOLERANCE = 0.1  # points of tracking
TOP1_IMAGES = 5000
# PR 16, pooled tracking on naver ViT-B, (rows, columns). A100, torch 2.10.
PR16 = {
    ("224", "both"): (83.0849839, 49.3331205), ("224", "rows"): (88.8941755, 23.6957955),
    ("224", "columns"): (30.1813467, 48.1863565), ("224", "from_6_both"): (80.4694154, 17.4891025),
    ("448", "both"): (28.7729606, 16.0823714), ("448", "rows"): (40.4556965, 54.6393694),
    ("448", "columns"): (81.1421853, 27.5352351), ("448", "from_6_both"): (43.6089969, 19.3734079),
}


def arms(backbone):
    """{name: (tasks, function of the raw model that returns a context manager)}"""

    @contextmanager
    def edit(early=None, **axes):
        with rope_rescaled(backbone, SIZE, **axes):
            if early is None:
                yield
            else:
                with CONDITIONS[early](backbone):
                    yield

    return {
        "native": (TASKS, None),
        "both": (TASKS, lambda model: edit()),
        "rows": (("placement",), lambda model: edit(columns=False)),
        "columns": (("placement",), lambda model: edit(rows=False)),
        "from_6_both": (TASKS, lambda model: edit("from_6")),
    }


def table_gaps(backbone):
    """How far the rescaled 448 px table is from what the model has at 224 px. All three should be ~0."""
    rope, here, there = backbone.model.rope, SIZE // pets.PATCH, pets.SIZE // pets.PATCH

    def table(side, **axes):
        if not axes:
            return rope.get_embed((side, side)).reshape(side, side, -1)
        with rope_rescaled(backbone, SIZE, **axes):
            return rope.get_embed((side, side)).reshape(side, side, -1)

    small, native, both = table(there), table(here), table(here, rows=True, columns=True)
    # Naver: every second patch lands on a 224 px position. reg1_gap: the first 14 x 14 patches do.
    same = both[::2, ::2] if rope.ref_feat_shape is None else both[:there, :there]
    gaps = {"both": same - small}
    # One axis on its own must leave the first line of the other axis alone.
    rows, columns = table(here, rows=True, columns=False), table(here, rows=False, columns=True)
    gaps["rows"] = torch.cat([(rows[:, 0] - both[:, 0]).flatten(), (rows[0] - native[0]).flatten()])
    gaps["columns"] = torch.cat([(columns[0] - both[0]).flatten(), (columns[:, 0] - native[:, 0]).flatten()])
    return {k: float(v.abs().max()) for k, v in gaps.items()}


def reading(name, outputs, reference, used):
    """The rule in README.md. Margins are paired by image: tracking minus two thirds of the 224 px tracking."""
    found = {}
    before = per_image("placement", reference, used["224"])
    for readout in READOUTS:
        rows = {}
        for head in ("224", "rescaled"):
            after = per_image("placement", outputs[head]["both"]["placement"], used[head])
            for axis in "yx":
                key = f"tracking_{readout}_{axis}"
                margin = after[key] - SHARE * before[key]
                rows[f"{head}_{axis}"] = {
                    "tracking": float(after[key].mean()), "line": float(SHARE * before[key].mean()),
                    "margin": (float(margin.mean()), float(margin.std(ddof=1) / len(margin) ** 0.5)),
                    "passes": bool(margin.mean() >= 0),
                }
        old, new = (all(rows[f"{head}_{axis}"]["passes"] for axis in "yx") for head in ("224", "rescaled"))
        verdict = "scaling explains it" if old else "scaling is not the whole reason" if new else "open"
        found[readout] = {**rows, "verdict": verdict if name in NAVER else "read on its own"}
    return found


def checks(name, results, reference, gaps, still, replay, full):
    gates = {f"rotation table, {k}": (v < 1e-5, f"largest gap {v:.1e}") for k, v in gaps.items()}
    if full:
        records = [json.loads((HEADS.parent / f"{name}{at}.json").read_text()) for at in ("", f"_{SIZE}")]
        pairs = {
            "PR 14 at 224 px": (reference, records[0]["results"]["intact"]["placement"]),
            "PR 14 at 448 px, 224 heads": (results["224"]["native"]["placement"],
                                           records[1]["heads_224"]["results"]["intact"]["placement"]),
            "PR 14 at 448 px, 448 heads": (results["448"]["native"]["placement"],
                                           records[1]["results"]["intact"]["placement"]),
        }
        for label, (ours, known) in pairs.items():
            gap = max(abs(ours[k][0] - known[k][0]) for k in known if k.startswith("tracking"))
            gates[label] = (gap <= ANCHOR_TOLERANCE, f"largest gap {gap:.4f}")
        if name == "naver":
            gap = max(abs(results[head][arm]["placement"][f"tracking_pooled_{axis}"][0] - value)
                      for (head, arm), pair in PR16.items() for axis, value in zip("yx", pair))
            gates["PR 16, 16 values"] = (gap <= ANCHOR_TOLERANCE, f"largest gap {gap:.4f}")
    gates["no movement without rotations"] = (bool(still < NO_MOVEMENT), f"largest {still:.1e}% of the shift")
    gates["backbone unchanged after every arm"] = (replay, "features replayed bit for bit")
    return gates


def run(name, small, data, out, frozen, batch_size=16, limit=None):
    """small and data are the 224 and 448 px arrays, frozen the {"224": heads, "448": heads} from the repo."""
    start = time.time()
    backbone = load_backbone(name)
    gaps = table_gaps(backbone)
    sample = backbone.normalise(data.images[data.rows("test", 2)])
    with torch.no_grad():
        before = backbone.features(sample)
    todo = arms(backbone)
    used = {**frozen, "rescaled": fit_heads(backbone, data, todo["both"][1], batch_size)}
    used["rescaled"].save(out / "heads" / f"{name}_scaling_{SIZE}.npz")
    reference = predict(backbone, small, used["224"], ("placement",), None, limit, 4 * batch_size)["placement"]
    outputs = {head: {} for head in used}
    for arm, (tasks, edit) in todo.items():
        for head, found in zip(used, predict(backbone, data, list(used.values()), tasks, edit, limit, batch_size)):
            outputs[head][arm] = found
    # No rotations at all: nothing can move, whichever way the table is scaled.
    off = predict(backbone, data, used["rescaled"], ("placement",), "off", 100, batch_size)["placement"]
    still = max(np.abs(v).max() for k, v in per_image("placement", off, used["rescaled"]).items()
                if k.startswith(("tracking", "leak")))
    with torch.no_grad():
        replay = torch.equal(backbone.features(sample), before)

    def over(first, second):
        """Paired differences on the tasks both arms have."""
        return {
            head: {t: compare(t, found[first][t], found[second][t], used[head]) for t in found[first] if t in found[second]}
            for head, found in outputs.items()
        }

    results = {head: {arm: {t: summarise(t, o, used[head]) for t, o in tasks.items()} for arm, tasks in found.items()}
               for head, found in outputs.items()}
    anchor = summarise("placement", reference, used["224"])
    record = {
        "model": name, "checkpoint": MODELS[name][0], "size": SIZE,
        "native": "counts in patches" if backbone.model.rope.ref_feat_shape is None else "stretches with the image",
        "heads": {head: h.digest() for head, h in used.items()},
        "penalties": {t: getattr(used["rescaled"], f"{t}_penalty").tolist() for t in TASKS[1:]},
        "tracking_224": anchor, "results": results,
        "change": {arm: over(arm, "native") for arm in ("both", "rows", "columns")},
        "lost_after_recovery": over("both", "from_6_both"),
        # New heads on the rescaled model against the 448 px heads on the native one: is anything lost for good?
        "new_minus_native": {t: compare(t, outputs["rescaled"]["both"][t], outputs["448"]["native"][t], used["448"])
                             for t in TASKS},
        "reading": reading(name, outputs, reference, used),
        "gates": checks(name, results, anchor, gaps, still, replay, limit is None),
        "images": {t: len(o["rows"]) for t, o in outputs["224"]["native"].items()},
        "minutes": round((time.time() - start) / 60, 2), "environment": environment(),
    }
    (out / "outputs").mkdir(parents=True, exist_ok=True)
    arrays = {f"{head}/{arm}/{t}/{k}": v for head, found in outputs.items() for arm, tasks in found.items()
              for t, o in tasks.items() for k, v in o.items()}
    arrays.update({f"reference/placement/{k}": v for k, v in reference.items()})
    np.savez_compressed(out / "outputs" / f"{name}_scaling_{SIZE}.npz", **{
        k: v.astype(np.float32) if v.dtype == np.float64 else v.astype(np.int32) if v.dtype == np.int64 else v
        for k, v in arrays.items()
    })
    (out / f"{name}_scaling_{SIZE}.json").write_text(json.dumps(record, indent=1))
    return record


@torch.no_grad()
def top1(name, images, out, batch_size=32):
    """ImageNet top-1 at 448 px, native against rescaled, on the same images. No head of ours is involved."""
    start = time.time()
    backbone = load_backbone(name, size=SIZE)
    right = {"native": [], "both": []}
    for i in range(0, len(images), batch_size):
        batch = images[i : i + batch_size]
        x = torch.stack([backbone.processor(item["image"].convert("RGB")) for item in batch]).to(backbone.device)
        labels = np.array([item["label"] for item in batch])
        right["native"].append(backbone.model(x).argmax(-1).cpu().numpy() == labels)
        with rope_rescaled(backbone, SIZE):
            right["both"].append(backbone.model(x).argmax(-1).cpu().numpy() == labels)
    right = {arm: 100.0 * np.concatenate(v) for arm, v in right.items()}
    right["both_minus_native"] = right["both"] - right["native"]
    record = {
        "model": name, "size": SIZE, "images": len(images),
        "top1": {arm: (float(v.mean()), float(v.std(ddof=1) / len(v) ** 0.5)) for arm, v in right.items()},
        "correct": {arm: "".join("01"[int(c > 0)] for c in right[arm]) for arm in ("native", "both")},
        "minutes": round((time.time() - start) / 60, 2), "environment": environment(),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}_scaling_top1_{SIZE}.json").write_text(json.dumps(record, indent=1))
    return record


def show(record):
    print(f"\n{record['model']} at {record['size']} px, {record['minutes']} min")
    if "top1" in record:
        print("  top-1", {k: f"{v:.2f} +- {e:.2f}" for k, (v, e) in record["top1"].items()}, flush=True)
        return
    move = lambda t: " ".join(f"{t[f'tracking_{r}_{a}'][0]:7.2f}" for r in READOUTS for a in "yx")  # noqa: E731
    print(f"  {'tracking: pooled rows, columns, prefix rows, columns':52s} | mIoU")
    print(f"  {'224 heads at 224 px':24s} {move(record['tracking_224'])}")
    for head, found in record["results"].items():
        for arm, tasks in found.items():
            iou = f" | {tasks['segmentation']['miou'][0]:.2f}" if "segmentation" in tasks else ""
            print(f"  {head + ' heads, ' + arm:24s} {move(tasks['placement'])}{iou}")
    for readout, rows in record["reading"].items():
        for key, row in rows.items():
            if key != "verdict":
                print(f"  {readout:6s} {key:10s} {row['tracking']:6.2f}, line {row['line']:6.2f}, margin "
                      f"{row['margin'][0]:+6.2f} +- {row['margin'][1]:.2f}", "passes" if row["passes"] else "misses")
        print(f"  {readout}: {rows['verdict']}")
    for gate, (passed, detail) in record["gates"].items():
        print("  PASS" if passed else "  FAIL", gate, "-", detail, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", choices=("naver", "small", "reg1_gap"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=None, help="prepared Pets folder, or $DENSE_DATA")
    parser.add_argument("--top1", action="store_true", help=f"ImageNet top-1 on {TOP1_IMAGES} validation images")
    args = parser.parse_args()
    torch.backends.cudnn.deterministic = True
    images = None
    for name in args.models:
        path = args.out / f"{name}_scaling_{'top1_' if args.top1 else ''}{SIZE}.json"
        if path.exists():
            pass
        elif args.top1:
            from experiments.common import load_imagenet

            if images is None:
                stream = load_imagenet(dataset_id="benjamin-paine/imagenet-1k-256x256", fallback_id=None)
                images = list(islice(stream, TOP1_IMAGES))
            top1(name, images, args.out)
        else:
            frozen = {str(size): load_heads(name, size) for size in (pets.SIZE, SIZE)}
            run(name, pets.load(args.data), pets.load(args.data, SIZE), args.out, frozen)
        show(json.loads(path.read_text()))
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
