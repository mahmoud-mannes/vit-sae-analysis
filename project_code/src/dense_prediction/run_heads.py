"""Do the heads that rebuild position after early RoPE is removed matter for dense tasks?

    python -m dense_prediction.run_heads --models naver small reg1_gap --out OUT
    python -m dense_prediction.run_heads --models naver small reg1_gap --out OUT --read

The arms are those of RB-0 and RB-7: rotations off in blocks 0-5, and then also in one head, in the six top
SSDC heads, or in one of RB-7's 48 random sets with the same number of heads per block. README.md has the
design and the reading rules. Writes OUT/<model>_heads.json, OUT/parts/ (per-image arrays, one file per
stage) and OUT/<model>_heads_from_6.npz (the heads trained under recovery). Finished stages are skipped, so
a stopped run can be started again with the same command. --read only redoes the analysis, on a CPU.
"""

import argparse
import csv
import json
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from . import pets, scenes
from .backbones import MODELS, heads_off, load_backbone, rope_off
from .run_baselines import USABLE_TRACKING, environment
from .suite import (
    HEADS, N_PLACEMENT_TEST, NO_MOVEMENT, REPO, _batches, _bootstrap, _canvases, _pool, confusion, fit_heads,
    load_heads, miou, per_image, predict,
)

ROPE_RUNS = REPO / "results" / "runs" / "imagenet1k_val" / "rope_interventions"
ADE_RUNS = REPO / "results" / "runs" / "ade20k_val" / "dense_prediction"
WINDOW = range(6)
BLOCKS = range(6, 11)  # our heads read the input of block 11, so its own heads cannot matter here
NAMED = {"naver": (6, 6), "small": (7, 4), "reg1_gap": (6, 9)}  # Section 4.5
MEASURES = ("pets_miou", "ade_miou", "rows", "columns")
TOLERANCE = 0.1  # points, against our earlier runs
PERMUTATIONS = 10000


# --------------------------------------------------------------------------- #
# Arms
# --------------------------------------------------------------------------- #


def single(block, head):
    return f"s_b{block}_h{head}"


def rb7(name):
    return json.loads((ROPE_RUNS / "rb7" / f"rb7d_{name}.json").read_text())


def arms(name):
    """{arm: {block: [heads without rotations]}} on top of the window, named as in the RB files."""
    run = rb7(name)
    read = lambda chosen: {int(block): sorted(heads) for block, heads in chosen.items()}  # noqa: E731
    found = {"window": {}, "top6": read(run["config"]["top6"])}
    found.update({single(b, h): {b: [h]} for b in BLOCKS for h in range(run["n_heads"])})
    found.update({f"null{i:02d}": read(chosen) for i, chosen in enumerate(run["sets"])})
    return found


def _rows(path, name):
    with open(ROPE_RUNS / path) as file:
        return [row for row in csv.DictReader(file) if row["model"] == name and int(row["block"]) in BLOCKS]


def published(name):
    """What RB-0, RB-2 and RB-7 measured for the same arms at 224 px on ImageNet."""
    run = rb7(name)
    key = lambda row: single(int(row["block"]), int(row["head"]))  # noqa: E731
    top1 = {arm: 100 * (run["acc"]["window"]["acc"] - run["acc"][arm]["acc"]) for arm in run["acc"] if arm != "window"}
    top1.update({key(row): float(row["acc_cost"]) for row in _rows("rb0/w8_singles_acc.csv", name)})
    return {
        "ssdc": {key(row): float(row["cost_b11"]) for row in _rows("rb0/w8_singles_ssdc.csv", name)},
        "top1": top1,
        "axis": {key(row): row["favours"] for row in _rows("rb2/rb2_axis_map.csv", name) if row["favours"] in ("row", "col")},
    }


# --------------------------------------------------------------------------- #
# Forward passes: blocks 0-5 once, blocks 6-10 once per arm
# --------------------------------------------------------------------------- #


class _Reached(Exception):
    pass


@contextmanager
def _branch(backbone, x):
    """Run the shared blocks once. Yields a function from an arm to the tokens at the tap."""
    caught = []

    def stop(module, args, kwargs):
        caught.append((args, kwargs))
        raise _Reached

    first = len(WINDOW)
    with rope_off(backbone, WINDOW):
        handle = backbone.blocks[first].register_forward_pre_hook(stop, with_kwargs=True)
        try:
            backbone.model(x)
        except _Reached:
            pass
        finally:
            handle.remove()
    (args, kwargs), = caught

    def features(chosen):
        tokens = args[0]
        with heads_off(backbone, chosen, window=()):
            for block in backbone.blocks[first:-1]:
                tokens = block(tokens, *args[1:], **kwargs)
        return backbone.tap(tokens)

    yield features


def _told(label, batches):
    """The same batches, with a line in the log after each quarter."""
    start = time.time()
    for i, batch in enumerate(batches, 1):
        yield batch
        if 4 * i // len(batches) > 4 * (i - 1) // len(batches):
            print(f"  {label}: {i}/{len(batches)} batches, {(time.time() - start) / 60:.1f} min", flush=True)


def _placements(data, limit):
    rows = data.rows("test", limit or N_PLACEMENT_TEST, valid_only=True)
    return rows, data.layout.test_placements()


@torch.no_grad()
def score_pets(backbone, data, todo, used, limit=None, batch_size=64):
    """Segmentation counts [arm, heads, image, 4] and placement predictions [arm, heads, image, 4, readout, axis]."""
    device = backbone.device
    weights = [{k: torch.as_tensor(getattr(h, k)).to(device) for k in
                ("segmentation_w", "segmentation_b", "placement_w", "placement_b")} for h in used.values()]
    rows, counts = data.rows("test", limit), []
    for batch in _told("segmentation", _batches(rows, batch_size)):
        masks = torch.as_tensor(data.masks[batch]).to(device)
        with _branch(backbone, backbone.normalise(data.images[batch])) as features:
            found = []
            for chosen in todo.values():
                patches = features(chosen)[:, backbone.n_prefix :]
                found.append(torch.stack([confusion(patches, t["segmentation_w"], t["segmentation_b"], masks)
                                          for t in weights]))
            counts.append(torch.stack(found).cpu().numpy())
    moved, places = _placements(data, limit)
    guesses, targets = [], []
    for batch in _told("placement", _batches(moved, batch_size // 4)):
        canvas, target = _canvases(backbone, data, batch, np.repeat(places[None], len(batch), 0))
        with _branch(backbone, canvas) as features:
            found = []
            for chosen in todo.values():
                pooled = _pool(backbone, features(chosen)).unflatten(0, target.shape[:2])
                found.append(torch.stack([torch.einsum("...rd,rda->...ra", pooled, t["placement_w"]) + t["placement_b"]
                                          for t in weights]))
            guesses.append(torch.stack(found).cpu().numpy())
        targets.append(target)
    return {
        "arms": np.array(list(todo)), "heads": np.array(list(used)), "segmentation_rows": rows,
        "confusion": np.concatenate(counts, 2).astype(np.int32), "placement_rows": moved,
        "prediction": np.concatenate(guesses, 2).astype(np.float32), "target": np.concatenate(targets),
        "shift": np.array(data.layout.shift / data.layout.side),
    }


@torch.no_grad()
def score_scenes(backbone, data, todo, head, limit=None, batch_size=64):
    """scenes.predict for every arm: pixel counts [arm, image, 3, 150] with the frozen head."""
    w, b = (torch.as_tensor(v).to(backbone.device) for v in (head.w, head.b))
    rows, side, counts = np.arange(len(data.images["val"]))[:limit], data.size // pets.PATCH, []
    for batch in _told("ADE20K", _batches(rows, batch_size)):
        labels = torch.as_tensor(data.labels["val"][batch]).to(backbone.device).long()
        with _branch(backbone, backbone.normalise(data.images["val"][batch])) as features:
            found = []
            for chosen in todo.values():
                scores = (features(chosen)[:, backbone.n_prefix :] @ w.T + b).transpose(1, 2).unflatten(2, (side, side))
                found.append(torch.cat([scenes._count(*few) for few in zip(scores.split(4), labels.split(4))]))
            counts.append(torch.stack(found).cpu().numpy())
    return {"arms": np.array(list(todo)), "rows": rows, "counts": np.concatenate(counts, 1).astype(np.int32)}


@torch.no_grad()
def path_gaps(backbone, data, todo):
    """The short path against the model's own full forward pass, on natural and placed images."""
    batch = data.rows("test", 8, valid_only=True)
    canvas, _ = _canvases(backbone, data, batch, np.repeat(data.layout.test_placements()[None], len(batch), 0))
    gaps = {}
    for kind, x in (("natural", backbone.normalise(data.images[batch])), ("placed", canvas)):
        with _branch(backbone, x) as features:
            for arm in ("window", "top6", "null00", *(a for a in todo if a.endswith("_h0"))):
                with heads_off(backbone, todo[arm]):
                    full = backbone.features(x)
                gaps[f"{arm}, {kind}"] = float((features(todo[arm]) - full).abs().max())
            # Every head of a block one by one is the block without rotations.
            with rope_off(backbone, [*WINDOW, 6]):
                full = backbone.features(x)
            every = range(backbone.blocks[6].attn.num_heads)
            gaps[f"all heads of block 6, {kind}"] = float((features({6: every}) - full).abs().max())
    return gaps


# --------------------------------------------------------------------------- #
# Reading
# --------------------------------------------------------------------------- #


def _ranks(x):
    """Average ranks, like scipy's rankdata."""
    _, inverse, counts = np.unique(np.asarray(x), return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2)[inverse]


def spearman(x, y):
    a, b = _ranks(x), _ranks(y)
    return float("nan") if a.std() == 0 or b.std() == 0 else float(np.corrcoef(a, b)[0, 1])


def within_blocks(blocks, x, y, permutations=PERMUTATIONS, seed=0):
    """RB-7's test: the mean over blocks of Spearman's rho, with y shuffled inside each block for the p value."""
    blocks, x, y = np.asarray(blocks), np.asarray(x, float), np.asarray(y, float)
    index = [np.flatnonzero(blocks == b) for b in np.unique(blocks)]
    index = [i for i in index if np.ptp(x[i]) and np.ptp(y[i])]  # a block without any differences says nothing
    if not index:
        return {"rho": float("nan"), "p": float("nan")}
    stat, rng = np.mean([spearman(x[i], y[i]) for i in index]), np.random.default_rng(seed)
    unit = lambda v: (v - v.mean()) / np.linalg.norm(v - v.mean())  # noqa: E731
    ranked = [(unit(_ranks(x[i])), unit(_ranks(y[i]))) for i in index]
    null = [np.mean([a @ b[rng.permutation(len(b))] for a, b in ranked]) for _ in range(permutations)]
    # The margin keeps ties with the observed value, which rounding could otherwise split.
    return {"rho": float(stat), "p": float((np.sum(np.abs(null) >= abs(stat) - 1e-12) + 1) / (permutations + 1))}


def placement_outputs(found, h, arm):
    """One arm in the form suite.per_image takes."""
    return {"rows": found["placement_rows"], "prediction": found["prediction"][arm, h], "target": found["target"],
            "shift": found["shift"]}


def tables(pets_found, scenes_found):
    """{measure: {arm: (score, SE)}} and {measure: {arm: (cost against the window, paired SE)}}."""
    names, heads = list(pets_found["arms"]), list(pets_found["heads"])
    at, scores, costs, moves = names.index("window"), {}, {}, {}
    mean = lambda v: (float(v.mean()), float(v.std(ddof=1) / len(v) ** 0.5))  # noqa: E731
    for h, kind in enumerate(heads):
        tail = "" if kind == "frozen" else "_from_6_head"
        counts = pets_found["confusion"][:, h]
        scores[f"pets_miou{tail}"] = {a: (float(miou(c.sum(0))), float(_bootstrap(c).std(ddof=1)))
                                      for a, c in zip(names, counts)}
        costs[f"pets_miou{tail}"] = {
            a: (float(miou(counts[at].sum(0)) - miou(c.sum(0))), float(_bootstrap(counts[at], c).std(ddof=1)))
            for a, c in zip(names, counts) if a != "window"
        }
        found = {a: per_image("placement", placement_outputs(pets_found, h, i), None) for i, a in enumerate(names)}
        for readout in ("pooled", "prefix"):
            for axis, label in (("y", "rows"), ("x", "columns")):
                key = label + ("_prefix" if readout == "prefix" else "") + ("" if kind == "from_6" else "_frozen_head")
                track = {a: v[f"tracking_{readout}_{axis}"] for a, v in found.items()}
                scores[key] = {a: mean(v) for a, v in track.items()}
                costs[key] = {a: mean(track["window"] - v) for a, v in track.items() if a != "window"}
                # Tracking can drift past 100, so also the distance from a perfect move.
                off = {a: np.abs(v - 100) for a, v in track.items()}
                scores[f"{key}_error"] = {a: mean(v) for a, v in off.items()}
                costs[f"{key}_error"] = {a: mean(v - off["window"]) for a, v in off.items() if a != "window"}
                moves[key] = track
    counts = scenes_found["counts"]
    if list(scenes_found["arms"]) != names:
        raise ValueError("the two datasets scored different arms")
    window = {"rows": scenes_found["rows"], "counts": counts[at]}
    scores["ade_miou"], costs["ade_miou"] = {}, {}
    for a, c in zip(names, counts):
        output = {"rows": scenes_found["rows"], "counts": c}
        scores["ade_miou"][a] = scenes.summarise(output)["miou"]
        if a != "window":
            costs["ade_miou"][a] = scenes.compare(window, output)["miou"]
    return scores, costs, moves


def usable(scores, off):
    """Is there anything to lose? mIoU above no position, tracking above the suite's 25%, both by 3 SE."""
    flags = {}
    for measure in MEASURES:
        value, error = scores[measure]["window"]
        if measure.endswith("miou"):
            base, spread = off[measure]
            flags[measure] = bool(value - base > 3 * (error**2 + spread**2) ** 0.5)
        else:
            flags[measure] = bool(value >= USABLE_TRACKING and value > 3 * error)
    return flags


def axis_shares(moves, labels, draws=2000, seed=0):
    """For heads that RB-2 calls row or column heads: the share of tracking lost on their own axis minus the other's."""
    window = np.stack([moves["rows"]["window"], moves["columns"]["window"]])
    n, rng = window.shape[1], np.random.default_rng(seed)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=draws) / n
    base, base_draws = window.mean(1), weights @ window.T
    found = {}
    for arm, label in labels.items():
        after = np.stack([moves["rows"][arm], moves["columns"][arm]])
        lost, lost_draws = 1 - after.mean(1) / base, 1 - weights @ after.T / base_draws
        own, other = (0, 1) if label == "row" else (1, 0)
        gap, error = lost[own] - lost[other], (lost_draws[:, own] - lost_draws[:, other]).std(ddof=1)
        found[arm] = {"axis": label, "rows_lost": float(lost[0]), "columns_lost": float(lost[1]),
                      "own_minus_other": (float(gap), float(error)), "keeps": bool(gap > 2 * error)}
    return found


def read(name, scores, costs, moves, known, off):
    """The rules in README.md."""
    ok = usable(scores, off)
    singles = [a for a in costs["pets_miou"] if a.startswith("s_")]
    blocks = [int(a.split("_")[1][1:]) for a in singles]
    nulls = [a for a in costs["pets_miou"] if a.startswith("null")]
    named, found = single(*NAMED[name]), {}
    for measure, cost in costs.items():
        value = {a: c[0] for a, c in cost.items()}
        null = np.array([value[a] for a in nulls])
        below = int((null < value["top6"]).sum())
        ranking = sorted(singles, key=lambda a: -value[a])
        tests = {
            kind: {"rho": spearman([known[kind][a] for a in singles], [value[a] for a in singles]),
                   "within_blocks": within_blocks(blocks, [known[kind][a] for a in singles], [value[a] for a in singles])}
            for kind in ("ssdc", "top1")
        }
        rank = 1 + ranking.index(named)
        found[measure] = {
            "usable": ok.get(measure),
            "top6": {"cost": cost["top6"], "null_mean": float(null.mean()), "null_95": float(np.percentile(null, 95)),
                     "null_max": float(null.max()), "sets_below": below, "sets": len(nulls),
                     "verdict": "holds" if below == len(nulls) else
                     "holds at 95%" if below >= np.ceil(0.95 * len(nulls)) else "does not hold"},
            "single_heads": tests, "tracks_ssdc": bool(
                tests["ssdc"]["rho"] > 0 and tests["ssdc"]["within_blocks"]["rho"] > 0
                and tests["ssdc"]["within_blocks"]["p"] < 0.05),
            "named_head": {"head": named, "cost": cost[named], "rank": rank, "of": len(singles), "keeps_rank": rank <= 3},
            "costliest": [(a, cost[a]) for a in ranking[:5]],
            "sets_against_top1": spearman([known["top1"][a] for a in ("top6", *nulls)],
                                          [value[a] for a in ("top6", *nulls)]),
        }
        if ok.get(measure) is False:  # nothing to lose, so no verdict
            found[measure]["top6"]["verdict"] = found[measure]["tracks_ssdc"] = "not usable"
            found[measure]["named_head"]["keeps_rank"] = "not usable"
    held = [found[m]["top6"]["verdict"] != "does not hold" for m in MEASURES if ok[m]]
    overall = "carries over" if all(held) else "partly carries over" if any(held) else "does not carry over"
    axes = axis_shares(moves, known["axis"]) if ok["rows"] and ok["columns"] else "not usable"
    return {"measures": found, "axes": axes, "overall": overall if held else "not usable"}


# --------------------------------------------------------------------------- #
# Running
# --------------------------------------------------------------------------- #


def records(name):
    """Our merged results for the window and for no position."""
    pets_run, pets_refit = (json.loads((HEADS.parent / f"{name}{tail}.json").read_text()) for tail in ("", "_refit_from_6"))
    ade = json.loads((ADE_RUNS / f"{name}.json").read_text())["results"]
    names = {f"{label}{tail}": f"tracking_{readout}_{axis}" for readout, tail in (("pooled", ""), ("prefix", "_prefix"))
             for axis, label in (("y", "rows"), ("x", "columns"))}
    before, after = pets_run["results"]["from_6"], pets_refit["results"]["from_6_refit"]
    window = {"pets_miou": before["segmentation"]["miou"], "ade_miou": ade["own/from_6"]["miou"],
              "pets_miou_from_6_head": after["segmentation"]["miou"]}
    window.update({f"{k}_frozen_head": before["placement"][v] for k, v in names.items()})
    window.update({k: after["placement"][v] for k, v in names.items()})
    off = {"pets_miou": pets_run["results"]["off"]["segmentation"]["miou"], "ade_miou": ade["own/off"]["miou"]}
    return {"window": window, "off": off, "from_6_heads": pets_refit["heads"]}


def analyse(name, out, side, full=True):
    """Everything after the forward passes. side holds what the GPU stages noted down."""
    with np.load(out / "parts" / f"{name}_pets.npz") as p, np.load(out / "parts" / f"{name}_ade.npz") as a:
        scores, costs, moves = tables(dict(p), dict(a))
        images = {"segmentation": len(p["segmentation_rows"]), "placement": len(p["placement_rows"]), "ade": len(a["rows"])}
    earlier, gates = records(name), dict(side["gates"])
    if full:
        gaps = {k: abs(scores[k]["window"][0] - v[0]) for k, v in earlier["window"].items()}
        worst = max(gaps, key=gaps.get)
        gates["window repeats our earlier runs"] = (gaps[worst] <= TOLERANCE, f"{len(gaps)} values, worst {worst} {gaps[worst]:.4f}")
    record = {
        "model": name, "checkpoint": MODELS[name][0], "size": pets.SIZE, "arms": arms(name),
        "scores": scores, "costs": costs, "off": earlier["off"],
        "reading": read(name, scores, costs, moves, published(name), earlier["off"]),
        "gates": gates, "images": images, "from_6_heads": side["from_6_heads"],
        "from_6_heads_match": side["from_6_heads"] == earlier["from_6_heads"],
        "minutes": side["minutes"], "environment": side["environment"],
    }
    (out / f"{name}_heads.json").write_text(json.dumps(record, indent=1))
    return record


def _save(path, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial.npz")
    np.savez_compressed(partial, **arrays)
    partial.replace(path)


def run(name, out, pets_data, scene_data, batch_size=64, limit=None):
    """pets_data and scene_data are functions, so a finished stage loads nothing."""
    note = out / "parts" / f"{name}_notes.json"
    side = json.loads(note.read_text()) if note.exists() else {"gates": {}, "minutes": {}}
    backbone, todo = load_backbone(name), arms(name)

    def stage(label, work):
        path, start = out / "parts" / f"{name}_{label}.npz", time.time()
        if path.exists():
            return
        sample = backbone.normalise(pets_data().images[pets_data().rows("test", 8)])
        with torch.no_grad():
            before = backbone.features(sample)
        arrays = work()
        with torch.no_grad():
            side["gates"][f"backbone unchanged after {label}"] = (
                torch.equal(backbone.features(sample), before), "features replayed bit for bit")
        side["minutes"][label], side["environment"] = round((time.time() - start) / 60, 2), environment()
        note.parent.mkdir(parents=True, exist_ok=True)
        note.write_text(json.dumps(side))
        _save(path, arrays)
        print(f"{name}: {label} done, {len(todo)} arms, {side['minutes'][label]} min", flush=True)

    def pets_stage():
        data = pets_data()
        gaps = path_gaps(backbone, data, todo)
        parts = {k: v for k, v in gaps.items() if not k.startswith("all heads")}
        side["gates"]["short path equals the full forward pass"] = (max(parts.values()) == 0, f"{len(parts)} cases, largest gap {max(parts.values()):.1e}")
        whole = max(v for k, v in gaps.items() if k.startswith("all heads"))
        side["gates"]["all heads of block 6 equal the block without rotations"] = (whole < 1e-3, f"largest gap {whole:.1e}")
        late = fit_heads(backbone, data, "from_6", batch_size)
        late.save(out / f"{name}_heads_from_6.npz")
        side["from_6_heads"] = late.digest()
        still = predict(backbone, data, late, ("placement",), "off", limit or 100, batch_size)["placement"]
        largest = max(np.abs(v).max() for k, v in per_image("placement", still, late).items() if k.startswith(("tracking", "leak")))
        side["gates"]["no movement without rotations"] = (bool(largest < NO_MOVEMENT), f"largest {largest:.1e}% of the shift")
        return score_pets(backbone, data, todo, {"frozen": load_heads(name), "from_6": late}, limit, batch_size)

    stage("pets", pets_stage)
    stage("ade", lambda: score_scenes(backbone, scene_data(), todo, scenes.load_head(name), limit, batch_size))
    return analyse(name, out, side, full=limit is None)


def show(record):
    print(f"\n{record['model']} at {record['size']} px, {len(record['arms'])} arms, minutes {record['minutes']}: {record['reading']['overall']}")
    order = [*MEASURES, *(k for k in record["costs"] if k not in MEASURES)]
    print(f"  {'measure':28s} {'window':>7s} {'top six cost':>15s} {'null mean / 95 / max':>22s}  sets  verdict | rho ssdc (within, p) | rho top-1 | named head rank")
    for key in order:
        row, window = record["reading"]["measures"][key], record["scores"][key]["window"]
        six, ssdc, top1, named = row["top6"], row["single_heads"]["ssdc"], row["single_heads"]["top1"], row["named_head"]
        print(f"  {key:28s} {window[0]:7.2f} {six['cost'][0]:8.2f} +- {six['cost'][1]:.2f} {six['null_mean']:7.2f} {six['null_95']:6.2f} "
              f"{six['null_max']:6.2f}  {six['sets_below']}/{six['sets']} {six['verdict']} | {ssdc['rho']:5.2f} ({ssdc['within_blocks']['rho']:5.2f}, "
              f"{ssdc['within_blocks']['p']:.4f}) | {top1['rho']:5.2f} | {named['rank']}/{named['of']} {named['cost'][0]:.2f} +- {named['cost'][1]:.2f}")
    for key in MEASURES:
        print(f"  costliest for {key}:", ", ".join(f"{a[2:]} {c:.2f}" for a, (c, _) in record["reading"]["measures"][key]["costliest"]))
    axes = record["reading"]["axes"]
    for arm, row in axes.items() if isinstance(axes, dict) else ():
        print(f"  {arm[2:]} ({row['axis']} head): rows lost {100 * row['rows_lost']:.1f}%, columns {100 * row['columns_lost']:.1f}%,",
              "keeps its axis" if row["keeps"] else "no clear axis")
    print("  heads trained under recovery", "equal" if record["from_6_heads_match"] else "differ from", "those of PR 14")
    for gate, (passed, detail) in record["gates"].items():
        print("  PASS" if passed else "  FAIL", gate, "-", detail, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", choices=list(NAMED), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=None, help="prepared Pets folder, or $DENSE_DATA")
    parser.add_argument("--scenes", type=Path, default=None, help="prepared ADE20K folder, or $ADE_DATA")
    parser.add_argument("--read", action="store_true", help="redo the analysis from OUT/parts")
    args = parser.parse_args()
    torch.backends.cudnn.deterministic = True
    loaded = {}

    def once(key, load):
        return lambda: loaded[key] if key in loaded else loaded.setdefault(key, load())

    for name in args.models:
        path = args.out / f"{name}_heads.json"
        if args.read:
            analyse(name, args.out, json.loads((args.out / "parts" / f"{name}_notes.json").read_text()))
        elif not path.exists():
            run(name, args.out, once("pets", lambda: pets.load(args.data)), once("ade", lambda: scenes.load(args.scenes)))
        show(json.loads(path.read_text()))
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
