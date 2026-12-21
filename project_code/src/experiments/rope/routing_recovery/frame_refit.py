"""Fit new order-invariant readouts, with no changes to the underlying model."""

import itertools
import json
from contextlib import nullcontext

import dense
import frame_edit as edit
import frame_extra as extra
import frame_run as run
import localize as loc
import numpy as np
import torch
from recovery_common import ROOT, check, model, provenance
from window_check import through_last

KEYS = (
    "intact",
    "full_mgr",
    "full_off",
    "full_m",
    "full_gr",
    "full_g",
    "full_r",
    "mz",
    "cr",
    "da",
    "x",
)


def condition(m, name, key, lookup):
    if key == "intact":
        return nullcontext()
    if key.startswith("full_"):
        return through_last(m, name, key[5:])
    return edit.change(m, name, key, lookup)


def refit(name):
    root = ROOT / "frame" / name
    out = root / "refit"
    inputs = json.loads((root / "extra/sources.json").read_text())
    assert inputs == provenance(inputs)
    run.lock(
        out,
        [*inputs, "frame_refit.py", "FRAME_REFIT.md", str(root / "extra/means.npz")],
    )
    m, _ = model(name)
    with np.load(root / "extra/means.npz") as f:
        pairs = {i: torch.as_tensor(f[f"b{i}"], device="cuda") for i in range(6, 11)}
    batches = [
        a
        for x, _ in itertools.islice(dense.dataset(m, "test", 224), 6)
        for a in x.split(16)
    ]
    _, r = m._pos_embed(m.patch_embed(batches[0].cuda()))
    lookup = edit.tables(m, pairs, r)
    for intact in (True, False):
        jobs = [
            k
            for k in KEYS
            if (k == "intact") == intact and not (out / (k + ".npz")).exists()
        ]
        if not jobs:
            continue
        # Cache just the input to block 6. The refit below uses an ordinary
        # pass through blocks 0–5 under the matching schedule instead.
        cache = {
            i: extra.translated(m, batches, i, "neutral", intact) for i in (0, 1, 3)
        }
        cache[2] = run.cached(m, not intact)["test"]
        for key in jobs:
            check()
            folder = root / "tiles" if intact else out / key
            with condition(m, name, key, lookup):
                readout = loc.fit(m, folder, "tiles")
                values = {
                    f"p{i}": run.predict(m, data, readout) for i, data in cache.items()
                }
                if intact:
                    with np.load(root / "intact.npz") as ref:
                        np.testing.assert_array_equal(ref["test"], values["p2"])
            assert all(np.isfinite(v).all() for v in values.values())
            assert np.max(np.abs(values["p0"] - values["p0"][:, :1])) < 1e-4
            if key == "full_off":
                assert all(np.max(np.abs(v - v[:, :1])) < 1e-4 for v in values.values())
            dense.npwrite(out / (key + ".npz"), **values)
            print(
                name,
                key,
                "row shift, patches",
                ((values["p2"][:, 1, :, 0] - values["p2"][:, 0, :, 0]) * 14)
                .mean(0)
                .round(4),
                flush=True,
            )
        del cache


if __name__ == "__main__":
    run.start()
    with torch.no_grad():
        for checkpoint in ("base", "small"):
            refit(checkpoint)
