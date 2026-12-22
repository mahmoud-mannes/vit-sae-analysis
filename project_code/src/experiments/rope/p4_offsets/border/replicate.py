"""Independent-image vertical placement replication, separate from the team suite."""
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import timm
import torch
from safetensors.torch import load_file
from torch.nn import functional as F

from .. import environment
from ..attention import MODELS, intervention, qkv
from ..run import checkpoint, lock_run, save_json
from ..spatial import WEIGHTS, sha
from . import core, middle, placement as pl
from .probe import HERE, OLD, arrays, main, tables


def centers(masks):
    """Tight class-1 rectangle, continuous y,x coordinates at pixel centers."""
    fg = masks == 1
    cols = []
    for occupied in (fg.any(2), fg.any(1)):
        first = occupied.int().argmax(1)
        past = occupied.shape[1] - occupied.flip(1).int().argmax(1)
        cols.append((first + past).float() / (2 * occupied.shape[1]))
    return torch.stack(cols, 1), fg.flatten(1).any(1)


def translated(points, tile_centers):
    return tile_centers + (points - 0.5) * (8 / 14)


def fit_boxes(model, dataset, loc):
    """Fit two intact-only checks, one on whole images and one on translated images."""
    store = {}
    result = {}

    def pooled(x):
        base, rope = pl.cache(model, [x])
        z = pl.run_layers(model, base, 6, 11, rope)[0]
        return model.blocks[11].norm1(z)[:, 1:].mean(1)

    for split in ("train", "dev"):
        parts = []
        for x, mask in dataset(model, split, 224):
            y, valid = centers(mask)
            for t, target, use in zip(x.split(16), y.split(16), valid.split(16)):
                tiled, locs = loc.tiles(t)
                boxes = translated(target.repeat_interleave(4, 0), locs.cuda())
                keep = use.repeat_interleave(4)
                parts.append((pooled(t)[use], target[use], pooled(tiled)[keep], boxes[keep]))
        store[split] = [torch.cat(group) for group in zip(*parts)]
        result[split + "_valid"] = np.array(len(store[split][0]))
    for i, key in ((0, "natural"), (2, "tile")):
        w, b, log = loc.fit_one(*store["train"][i:i+2], *store["dev"][i:i+2])
        result[key + "_weight"] = w.cpu().numpy()
        result[key + "_bias"] = b.cpu().numpy()
        result[key + "_lambda"] = np.array(log["penalty"])
    return result


def read(model, states, heads):
    batches = []
    for z in states:
        f = model.blocks[11].norm1(z)
        pool = f[:, 1:].mean(1)
        inputs = (pool, f[:, 0], pool, pool)
        y = torch.stack([x @ w + b for x, (w, b) in zip(inputs, heads)], 1)
        batches.append(y.cpu())
    return torch.cat(batches).unflatten(0, (-1, 2)).numpy()


def prefix_update(block, z, donor, which, rope):
    """Substitute just the patch K and/or V in the prefix query's attention."""
    if which not in ("k", "v", "kv", "self"):
        raise ValueError(which)
    a = block.attn
    _, dk, dv = qkv(a, block.norm1(donor))
    original = core.decompose

    def changed(q, k, v, bias):
        _, rows, gate, weights = original(q, k, v, bias)
        if "k" in which:
            k = torch.cat((k[:, :, :1], dk[:, :, 1:]), 2)
        if "v" in which:
            v = torch.cat((v[:, :, :1], dv[:, :, 1:]), 2)
        prefix = F.scaled_dot_product_attention(q[:, :, :1], k, v)
        return prefix, rows, gate, weights

    with patch.object(core, "decompose", changed):
        return block(z, rope=rope)


def route(model, clean, flipped, rope, which, opposite):
    """Replay donor patches from separate trajectories. Carry only the updated CLS."""
    out = []
    for source, bad in zip(clean, flipped):
        current = bad
        for block in model.blocks[9:11]:
            donor = pl.other_placement(source) if opposite else source
            current = torch.cat((current[:, :1], bad[:, 1:]), 1)
            current = prefix_update(block, current, donor, which, rope)
            bad = block(bad, rope=rope)
            source = block(source, rope=rope)
        # Pool is deliberately fixed to the flipped reference on this path.
        out.append(torch.cat((current[:, :1], bad[:, 1:]), 1))
    return out


def crossed(clean, wrong, arm):
    if arm == "patches":
        return torch.cat((wrong[:, :1], clean[:, 1:]), 1)
    if arm == "prefix":
        return torch.cat((clean[:, :1], wrong[:, 1:]), 1)
    if arm == "opposite":
        return crossed(pl.other_placement(clean), wrong, "patches")
    raise ValueError(arm)


def experiment(model, name, fixed, heads, data, folder):
    def setup(split):
        return pl.cache(model, [pl.images(t, 0) for t in data[split]])

    def predict(states, rope, start=6):
        return read(model, pl.run_layers(model, states, start, 11, rope), heads)

    def save(key, compute):
        row = checkpoint(folder, key, compute)
        pred = row["pred"]
        if pred.shape != (768, 2, 4, 2):
            raise ValueError(key)
        print(name, key, np.round(700 * np.diff(pred[..., 0], axis=1).mean((0, 1)), 3),
              flush=True)
        return pred

    with intervention(model, name, "floor"):
        z, rope = setup("test")
        save("off", lambda: {"pred": predict(z, rope)})
        del z
    with core.Controller(model, name, fixed, "tables").active() as c:
        z, rope = setup("test")
        save("tables", lambda: {"pred": predict(z, rope)})
        c.edit(axis=1, scales=pl.FULL)
        save("col", lambda: {"pred": predict(z, rope)})
        c.edit(axis=0, scales=pl.FULL)
        flip = save("row", lambda: {"pred": predict(z, rope)})
        if name == "naver":
            good, bad = pl.paired_states(c, z, rope)
            clean, wrong = good[8], bad[8]
            del good, bad
            c.edit()
            for arm in ("patches", "prefix", "opposite"):
                def swap(arm=arm):
                    states = [crossed(x, y, arm) for x, y in zip(clean, wrong)]
                    return {"pred": predict(states, rope, 9)}

                save("cross_" + arm, swap)
            for which in ("self", "k", "v", "kv"):
                for reverse in (False, True):
                    if reverse and which == "self":
                        continue
                    key = "read_" + which + ("_opposite" if reverse else "")

                    def substitute(which=which, reverse=reverse):
                        states = route(model, clean, wrong, rope, which, reverse)
                        return {"pred": read(model, states, heads)}

                    pred = save(key, substitute)
                    np.testing.assert_allclose(pred[:, :, [0, 2, 3]], flip[:, :, [0, 2, 3]],
                                               atol=1e-6, rtol=0)
                    if which == "self":
                        np.testing.assert_allclose(pred, flip, atol=1e-6, rtol=0)
            del clean, wrong
        del z
    with core.Controller(model, name, fixed, "native").active() as c:
        dev, rope = setup("dev")
        z, rope = setup("test")
        c.edit()
        save("native", lambda: {"pred": predict(z, rope)})
        good, bad = pl.paired_states(c, z, rope)
        clean, wrong = good[8], bad[8]
        del good, bad
        c.edit()
        impaired = save("global", lambda: {"pred": predict(wrong, rope, 9)})
        for control, select in (("middle", middle.middle_sites), ("adjacent", middle.original_sites)):
            with patch.object(core, "sites", select), patch.object(pl, "sites", select):
                factors = checkpoint(folder, control + "_match", lambda: pl.calibrate(c, dev, rope))
                donors = checkpoint(folder, control + "_donor", lambda: pl.donor_calibration(c, dev, rope))
                for axis, label in enumerate(("row", "col")):
                    for band in ("outer", "inner"):
                        def change(axis=axis, band=band):
                            scales = {i: torch.as_tensor(factors[f"{axis}_{band}_{i}"], device="cuda")
                                      for i in pl.LAYERS}
                            c.edit(band, axis, scales, record=True)
                            return dict(pred=predict(z, rope), **c.metrics())

                        save(f"{control}_{label}_{band}", change)
                c.edit()
                for j, group in enumerate((*pl.DONORS, "identity")):
                    def restore(scale, group=group):
                        states = []
                        for x, y in zip(clean, wrong):
                            src, idx = pl.donor_inputs(x, y, group)
                            states.append(core.replace(y, src, idx, scale))
                        return {"pred": predict(states, rope, 9),
                                "delta2": pl.donor_size(clean, wrong, group).cpu().numpy() * scale**2}

                    pred = save(f"{control}_copy_{group}", lambda: restore(1.0))
                    if group == "identity":
                        np.testing.assert_allclose(pred, impaired, atol=1e-6, rtol=0)
                    else:
                        scale = float(donors["scale"][j])
                        save(f"{control}_matched_{group}", lambda: restore(scale))


@torch.no_grad()
def run(name, work, output):
    sys.path.insert(0, str(OLD))
    import dense
    import localize
    import pets

    ref = HERE / "references" / name
    folder = output / name
    pets.manifest = work / "results/translation.json"
    pets.out = work / "inputs/translation.zip"
    split = json.loads(pets.manifest.read_text())
    head = HERE / "reg1_placement.npz" if name == "reg1_gap" else ref / "readout.npz"
    filename, expected = WEIGHTS[name]
    weight = work / "inputs" / filename
    if sha(weight) != expected or sha(pets.out) != split["sha256"]:
        raise RuntimeError("Wrong checkpoint or split")
    env = environment.inspect()
    if env["mismatches"] or env["loaded"] != json.loads((ref / "manifest.json").read_text())["env"]:
        raise RuntimeError("Environment mismatch")
    middle.validate()
    files = [Path(__file__), head, pets.manifest, ref / "tables_intact.npz",
             HERE / "PRELAUNCH.md", HERE / "REPLICATION.md",
             *(HERE / (k + ".py") for k in ("core", "placement", "middle", "probe", "replica_data")),
             *(OLD / (k + ".py") for k in ("dense", "localize", "pets")),
             *HERE.parent.glob("*.py")]
    lock_run(folder, dict(name=name, env=env["loaded"], backbone=expected,
                          sha256={f.name: sha(f) for f in files}))
    model = timm.create_model(MODELS[name], pretrained=False, dynamic_img_size=True)
    model.load_state_dict(load_file(weight), strict=True)
    model.cuda().eval()
    original = arrays(head)
    box = checkpoint(folder, "box", lambda: fit_boxes(model, dense.dataset, localize))
    heads = list(zip(original["w"], original["b"]))
    for key in ("natural", "tile"):
        heads.append(tuple(torch.as_tensor(box[key + "_" + k], device="cuda")
                           for k in ("weight", "bias")))
    data, targets = {}, []
    for part in ("dev", "test"):
        data[part] = []
        for x, mask in dense.dataset(model, part, 224):
            data[part].extend(x.split(32))
            if part == "test":
                y, valid = centers(mask)
                origin = y.new_tensor([[6, 7], [8, 7]]) / 14
                targets.append((translated(y[:, None], origin), valid))
    y, valid = [torch.cat(t).cpu().numpy() for t in zip(*targets)]
    checkpoint(folder, "target", lambda: dict(center=y, valid=valid))
    print(name, "box fit", box["train_valid"], box["dev_valid"], valid.sum(), flush=True)
    experiment(model, name, tables(ref), heads, data, folder)
    save_json(folder / "complete.json", {"model": name})


if __name__ == "__main__":
    main(run)
