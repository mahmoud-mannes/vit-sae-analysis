"""Score the relative bias decomposition and the real versus virtual moves."""

import itertools
import json

import dense
import frame_edit as edit
import frame_run as run
import intervene
import localize as loc
import numpy as np
import torch
import torch.nn.functional as F
from recovery_common import ROOT, check, embed, model, provenance, save
from window_check import through_last


def positions(radius):
    return torch.tensor([[-radius, 0], [radius, 0], [0, -radius], [0, radius]])


def canvas(x, radius, fill):
    thumb = F.interpolate(
        x, size=(128, 128), mode="bicubic", align_corners=False, antialias=True
    )
    frames = x.new_zeros(len(x), 4, 3, 224, 224)
    if fill == "color":
        frames += thumb.mean((2, 3), keepdim=True)[:, None]
    for k, (row, col) in enumerate((positions(radius) + 3).tolist()):
        frames[:, k, :, row * 16 : row * 16 + 128, col * 16 : col * 16 + 128] = thumb
    return frames.flatten(0, 1)


def translated(m, batches, radius, fill, ordinary=False):
    data = []
    for x in batches:
        z, r = embed(m, canvas(x, radius, fill))
        data.append((intervene.early(m, z, r, not ordinary), r))
    return data


def audit(m, name, sample, lookup):
    z, r = sample
    z = z[:8]
    baseline = loc.readouts(m, z, r)
    errors = {}
    for key in ("global", "dax", "zero"):
        delta = positions(0 if key == "zero" else 3).cuda()
        with edit.change(m, name, "shift" if key == "zero" else key, lookup, delta):
            test = loc.readouts(m, z, r)
        error = (test - baseline).norm() / baseline.norm()
        assert error < 1e-4, (key, error)
        errors[key] = float(error)
    return errors


def edge(m, name, out, head):
    batches = [
        a
        for x, _ in itertools.islice(dense.dataset(m, "test", 224), 6)
        for a in x.split(16)
    ]
    for fill in ("neutral", "color"):
        path = out / (fill + ".npz")
        if path.exists():
            continue
        check()
        results = {}
        origin = translated(m, batches, 0, fill)
        for radius in (1, 3):
            check()
            direction = positions(radius).cuda()
            real = translated(m, batches, radius, fill)

            def put(key, data, results=results, radius=radius):
                results[f"p{radius}_{key}"] = run.predict(m, data, head)

            with through_last(m, name, "off"):
                put("off", real)
            for key in ("mz", "cr"):
                with edit.change(m, name, key):
                    put(key, real)
            put("aligned", real)
            for key, delta in (
                ("centered", direction),
                ("opposed", 2 * direction),
                ("virtual", -direction),
            ):
                with edit.change(m, name, "shift", delta=delta):
                    put(key, origin if key == "virtual" else real)
            with edit.change(m, name, "global", delta=direction):
                put("global", real)
            put("intact", translated(m, batches, radius, fill, True))
            err = np.max(
                np.abs(results[f"p{radius}_global"] - results[f"p{radius}_aligned"])
            )
            assert err < 1e-4, err
            print(name, fill, radius, "global phase error", float(err), flush=True)
        dense.npwrite(path, **results)


def extra(name):
    root = ROOT / "frame" / name
    assert json.loads((root / "sources.json").read_text()) == provenance(run.SOURCES)
    out = root / "extra"
    deps = [
        *run.SOURCES,
        "frame_extra.py",
        "frame_edit.py",
        str(root / "tiles/readout.npz"),
        str(root / "natural/readout.npz"),
        str(root / "box/readout.npz"),
        str(root / "dense/head.npz"),
    ]
    run.lock(out, deps)
    m, _ = model(name)
    heads = run.heads(m, root)
    pending = [key for key in edit.EXTRA if not (out / (key + ".npz")).exists()]
    if pending:
        pairs, r = edit.means(m, itertools.islice(dense.dataset(m, "train", 224), 8))
        lookup = edit.tables(m, pairs, r)
        dense.npwrite(
            out / "means.npz", **{f"b{i}": v.cpu().numpy() for i, v in pairs.items()}
        )
        samples = run.cached(m)
        save(out / "checks.json", audit(m, name, samples["test"][0], lookup))
        for key in pending:
            check()
            with edit.change(m, name, key, lookup):
                v = run.evaluate(m, samples, heads)
            dense.npwrite(out / (key + ".npz"), **v)
            print(name, key, round(dense.score(v["cm"][:, None]), 4), flush=True)
        del samples
    edge(m, name, out, heads[0])


if __name__ == "__main__":
    run.start()
    with torch.no_grad():
        for checkpoint in ("base", "small"):
            extra(checkpoint)
