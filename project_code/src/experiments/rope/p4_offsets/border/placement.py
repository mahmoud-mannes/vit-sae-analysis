"""Matched border edits and residual restoration using paired translations."""

import json
import sys
from pathlib import Path

import numpy as np
import timm
import torch
from safetensors.torch import load_file
from torch.nn import functional as F

from ..attention import MODELS, intervention
from ..run import FRAME_SHA, checkpoint, save_json
from ..spatial import WEIGHTS, sha
from .core import Controller, match, replace, sites
from .probe import HERE, OLD, arrays, main, manifest, tables

BANDS = ("outer", "inner")
LAYERS = (6, 7, 8)
FULL = {i: 1.0 for i in LAYERS}
DONORS = ("outer", "inner", "opposite")


def images(x, axis):
    """Two order-preserving translations per source, with two blank rows on each side."""
    thumb = F.interpolate(
        x, size=(128, 128), mode="bicubic", align_corners=False, antialias=True
    )
    canvas = x.new_zeros(len(x), 2, 3, 224, 224)
    for slot, start in enumerate((2, 4)):
        i, j = (16 * start, 48) if axis == 0 else (48, 16 * start)
        canvas[:, slot, :, i : i + 128, j : j + 128] = thumb
    return canvas.flatten(0, 1)


def other_placement(z):
    return z.unflatten(0, (-1, 2)).flip(1).flatten(0, 1)


def run_layers(m, items, lo, hi, rope):
    outputs = []
    for z in items:
        for i in range(lo, hi):
            z = m.blocks[i](z, rope=rope)
        outputs.append(z)
    return outputs


def cache(m, data):
    items = []
    for x in data:
        z, r = m._pos_embed(m.patch_embed(x.cuda()))
        items.append(m.norm_pre(z))
    return run_layers(m, items, 0, 6, r), r


def predict(m, items, lo, r, head):
    """Use final normalized block input. Central-only auxiliary contrast excludes both donor bands."""
    y = []
    for z in run_layers(m, items, lo, 11, r):
        f = m.blocks[11].norm1(z)
        pooled = torch.stack(
            [f[:, 1:].mean(1), f[:, 0], f[:, 1 + 28 : 1 + 168].mean(1)], 1
        )
        w, b = head
        h = torch.stack(
            [pooled[:, i] @ w[k] + b[k] for i, k in enumerate((0, 1, 0))], 1
        )
        y.append(h)
    return torch.cat(y).unflatten(0, (-1, 2)).cpu().numpy()


def calibrate(c, items, r):
    # Advance the two calibration streams in lockstep, freezing earlier scales.
    saved = {}
    for axis in (0, 1):
        streams = [items, items]
        for i in LAYERS:
            size = []
            for band, current in zip(BANDS, streams):
                c.edit(band, axis, {i: 1.0}, record=True)
                run_layers(c.m, current, i, i + 1, r)
                size.append(torch.cat(c.stats[i, "head2"]).mean(0).sqrt())
            factors = match(*size)
            for b, band in enumerate(BANDS):
                saved[f"{axis}_{band}_{i}"] = factors[b].cpu().numpy()
                c.edit(band, axis, {i: factors[b]})
                streams[b] = run_layers(c.m, streams[b], i, i + 1, r)
    c.edit()
    return saved


def paired_states(c, items, r):
    clean, wrong = {}, {}
    for branch, storage in ((None, clean), (FULL, wrong)):
        c.edit(scales=branch)
        z = items
        for i in LAYERS:
            z = run_layers(c.m, z, i, i + 1, r)
            storage[i] = z
    c.edit()
    return clean, wrong


def donor_inputs(source, corrupt, group):
    idx = sites("inner" if group == "inner" else "outer", source.device)
    if group == "opposite":
        source = other_placement(source)
    if group == "identity":
        source = corrupt
    return source, idx


def donor_size(clean, wrong, group):
    rows = []
    for z, bad in zip(clean, wrong):
        src, idx = donor_inputs(z, bad, group)
        rows.append((src[:, idx + 1] - bad[:, idx + 1]).square().sum(-1).mean(-1))
    return torch.cat(rows)


def donor_calibration(c, items, r):
    clean, wrong = paired_states(c, items, r)
    norm = torch.stack(
        [donor_size(clean[8], wrong[8], k).mean().sqrt() for k in DONORS]
    )
    return {
        "rms": norm.cpu().numpy(),
        "scale": (norm.min() / norm.clamp_min(1e-20)).cpu().numpy(),
    }


def summaries(folder, key, func):
    row = checkpoint(folder, key, func)
    if "pred" in row:
        y = row["pred"]
        if y.shape != (768, 2, 3, 2):
            raise RuntimeError("wrong placement count")
        axis = int(key.startswith("x_"))
        print(
            folder.parent.name,
            folder.name,
            key,
            round(700 * float((y[:, 1, 0, axis] - y[:, 0, 0, axis]).mean()), 4),
            flush=True,
        )
    return row


def experiment(m, name, ref, folder, mode, data, head):
    def save(key, func):
        return summaries(folder, key, func)

    def setup(split, axis):
        items = [images(x, axis) for x in data[split]]
        return cache(m, items)

    if mode == "floor":
        for axis, k in enumerate(("y", "x")):

            def floor(axis=axis):
                with intervention(m, name, "floor"):
                    z, r = setup("test", axis)
                    return {"pred": predict(m, z, 6, r, head)}

            save(k + "_clean", floor)
        return
    c = Controller(m, name, tables(ref), mode)
    with c.active():
        dev, r = setup("dev", 0)
        multipliers = save("match", lambda: calibrate(c, dev, r))
        donor = save("donor", lambda: donor_calibration(c, dev, r))
        dev = None
        c.edit()
        x, r = setup("test", 1)

        def evaluate(base, band="all", axis=0, scales=None, record=False):
            c.edit(band, axis, scales, record)
            pred = predict(m, base, 6, r, head)
            return dict(pred=pred, **c.metrics())

        save("x_clean", lambda: evaluate(x))
        for axis, tag in enumerate(("row", "col")):
            save("x_" + tag, lambda axis=axis: evaluate(x, axis=axis, scales=FULL))
        x = None
        c.edit()
        y, r = setup("test", 0)
        save("y_clean", lambda: evaluate(y))
        save("y_col", lambda: evaluate(y, axis=1, scales=FULL))
        for axis, tag in enumerate(("row", "col")):
            for band in BANDS:
                scales = {
                    i: torch.as_tensor(multipliers[f"{axis}_{band}_{i}"], device="cuda")
                    for i in LAYERS
                }
                save(
                    f"y_{tag}_{band}",
                    lambda axis=axis, band=band, scales=scales: evaluate(
                        y, band, axis, scales, True
                    ),
                )
                save(
                    f"raw_{tag}_{band}",
                    lambda axis=axis, band=band: evaluate(y, band, axis, FULL, True),
                )
        clean, wrong = paired_states(c, y, r)

        def rescue(i, group, scale):
            items = []
            for z, bad in zip(clean[i], wrong[i]):
                src, idx = donor_inputs(z, bad, group)
                items.append(replace(bad, src, idx, scale))
            c.edit(scales=FULL)
            pred = predict(m, items, i + 1, r, head)
            update2 = donor_size(clean[i], wrong[i], group).cpu().numpy() * scale**2
            return {"pred": pred, "update2": update2}

        c.edit()
        impaired = save("y_row", lambda: {"pred": predict(m, wrong[8], 9, r, head)})
        identity = save("b8_identity", lambda: rescue(8, "identity", 1.0))
        np.testing.assert_allclose(
            identity["pred"], impaired["pred"], rtol=0, atol=1e-6
        )
        for i in (8, 6, 7):
            for j, group in enumerate(DONORS):
                save(f"b{i}_{group}", lambda i=i, group=group: rescue(i, group, 1.0))
                if i == 8:
                    scale = float(donor["scale"][j])
                    save(
                        f"matched_{group}",
                        lambda group=group, scale=scale: rescue(8, group, scale),
                    )


@torch.no_grad()
def run(name, work, output):
    sys.path.insert(0, str(OLD))
    import dense
    import localize as loc
    import pets

    ref = HERE / "references" / name
    parent = output / name
    audit = json.loads((parent / "probe/audit.json").read_text())
    if not (parent / "probe/summary.json").exists() or max(audit.values()) >= 1e-4:
        raise RuntimeError("probe preflight")
    model_file, expected = WEIGHTS[name]
    weight = work / "inputs" / model_file
    pets.out = work / "inputs/frame.zip"
    pets.manifest = work / "results/frame_data.json"
    if sha(weight) != expected or sha(pets.out) != FRAME_SHA:
        raise RuntimeError("Unexpected input")
    parts = json.loads(pets.manifest.read_text())["parts"]
    if (
        len(parts["test"]) != 768
        or len(parts["dev"]) != 192
        or set(parts["test"]) & set(parts["dev"] + parts["train"])
    ):
        raise RuntimeError("Invalid split")
    m = timm.create_model(MODELS[name], pretrained=False, dynamic_img_size=True)
    m.load_state_dict(load_file(weight), strict=True)
    m = m.cuda().eval()
    inputs = [
        Path(__file__),
        HERE / "probe.py",
        OLD / "localize.py",
        OLD / "dense.py",
        OLD / "recovery_common.py",
        OLD / "intervene.py",
        pets.manifest,
    ]
    if name == "reg1_gap":
        folder = parent / "intact_fit"
        manifest(folder, ref, "intact_fit", inputs)
        head = loc.fit(m, folder, "tiles")
        inputs.append(folder / "readout.npz")
    else:
        d = arrays(ref / "readout.npz")
        head = d["w"], d["b"]
    data = {
        split: [t for x, _ in dense.dataset(m, split, 224) for t in x.split(32)]
        for split in ("dev", "test")
    }
    save_json(parent / "pairs.json", {"test": parts["test"], "dev": parts["dev"]})
    for mode in ("floor", "tables", "native"):
        folder = parent / mode
        manifest(folder, ref, mode, inputs)
        experiment(m, name, ref, folder, mode, data, head)
        save_json(folder / "complete.json", {"name": name, "mode": mode})


if __name__ == "__main__":
    main(run)
