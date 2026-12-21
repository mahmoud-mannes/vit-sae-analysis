"""Check the two directions of a virtual shift on the second half of the test."""

import itertools
import json
from functools import partial
from unittest.mock import patch

import dense
import frame_edit as edit
import frame_extra as extra
import frame_run as run
import localize as loc
import numpy as np
import torch
from recovery_common import ROOT, check, model, provenance


def separate(q, k, v, r, offset, global_shift=False, *, direction):
    assert not global_shift and direction in ("query", "key")
    normal = shifted(q, k, v, r, torch.zeros_like(offset))
    moved = shifted(q, k, v, r, offset)
    cls, patches = (moved, normal) if direction == "query" else (normal, moved)
    return torch.cat((cls[:, :, :1], patches[:, :, 1:]), 2)


shifted = edit.shifted


def confirm(name):
    check()
    root = ROOT / "frame" / name
    deps = json.loads((root / "refit/sources.json").read_text())
    assert deps == provenance(deps)
    out = root / "conflict"
    run.lock(
        out,
        [
            *deps,
            "frame_conflict.py",
            "FRAME_CONFLICT.md",
            str(root / "refit/full_mgr/readout.npz"),
        ],
    )
    dst = out / "opposed.npz"
    if dst.exists():
        return
    m, _ = model(name)
    heads = {}
    for code, path in (("frozen", root / "tiles"), ("refit", root / "refit/full_mgr")):
        with np.load(path / "readout.npz") as raw:
            heads[code] = tuple(
                torch.as_tensor(raw[k], device="cuda") for k in ("w", "b")
            )
    items = itertools.islice(dense.dataset(m, "test", 224), 6, 12)
    data = extra.translated(m, [s for x, _ in items for s in x.split(16)], 3, "neutral")
    values = {}
    for arm in ("aligned", "opposed", "query", "key"):
        mover = partial(separate, direction=arm) if arm in ("query", "key") else shifted
        delta = extra.positions(0 if arm == "aligned" else 6).cuda()
        with (
            patch.object(edit, "shifted", mover),
            edit.change(m, name, "shift", delta=delta),
        ):
            feats = torch.cat([loc.readouts(m, z, r) for z, r in data])
            for code, head in heads.items():
                scores = loc.apply_readout(feats, *head).view(-1, 4, 2, 2)
                assert scores.shape == (384, 4, 2, 2) and scores.isfinite().all()
                values[code + "_" + arm] = scores.cpu().numpy()
                print(
                    name,
                    code,
                    arm,
                    ((scores[:, 1, :, 0] - scores[:, 0, :, 0]) * 14 / 6)
                    .mean(0)
                    .cpu()
                    .tolist(),
                    flush=True,
                )
    dense.npwrite(dst, **values)


if __name__ == "__main__":
    run.start()
    with torch.no_grad():
        for checkpoint in ("base", "small"):
            confirm(checkpoint)
