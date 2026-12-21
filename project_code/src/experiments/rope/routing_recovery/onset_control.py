"""Check the original frozen predictions and refit the same head within each condition."""

import json
import time

import numpy as np
import torch

import coords
import dense
import intervene
import onset
import onset_data
import pets
from recovery_common import ROOT, check, embed, images, model, provenance, save, setup
from onset_eval import all_conditions, rope_condition


@torch.no_grad()
def run(name):
    check()
    previous = ROOT / "onset" / name
    out = ROOT / "onset_control" / name
    conditions = list(all_conditions())
    dependencies = [
        *onset.SOURCES,
        "onset_control.py",
        "onset_eval.py",
        "rb7_eval.py",
        "ONSET_CONTROL.md",
        str(previous / "head.npz"),
        str(previous / "probe.npz"),
        *(
            str(previous / f"{key}.npz")
            for key, _, _ in conditions
            if key != "without_5"
        ),
    ]
    frozen = out / "sources.json"
    src = provenance(dependencies)
    assert json.loads((previous / "sources.json").read_text()) == provenance(
        onset.SOURCES
    )
    if frozen.exists():
        assert json.loads(frozen.read_text()) == src
    save(frozen, src)
    m, tf = model(name)
    original = dense.fit(m, previous)
    test = list(dense.dataset(m, "test", 224))
    for key, active, mode in conditions:
        check()
        dest = out / key / "result.npz"
        if dest.exists():
            continue
        if key == "without_5":
            extra = onset.evaluate(
                m,
                name,
                active,
                mode,
                test,
                *original,
                images(tf, 7072, 1024, 64),
                images(tf, 8096, 1024, 64),
                coords.load_state(previous / "probe.npz"),
            )
            dense.npwrite(out / "without_5.npz", **extra)
            expected = extra["cm"]
        else:
            with np.load(previous / f"{key}.npz") as prior:
                expected = prior["cm"]
        frozen_cm, refit_cm = [], []
        with rope_condition(m, name, key):
            # dense.fit normally supplies RoPE to every block. The adapter
            # overrides only the chosen blocks during both fit and evaluation.
            fitted = dense.fit(m, dest.parent)
            if key == "normal":
                assert all(torch.equal(a, b) for a, b in zip(original, fitted))
            for x, mask in test:
                z, r = embed(m, x)
                z = intervene.early(m, z, r, False)
                f = intervene.late(m, z, r, True)
                frozen_cm.append(dense.counts(f, *original, mask).sum(1))
                refit_cm.append(dense.counts(f, *fitted, mask).sum(1))
        old = torch.cat(frozen_cm).cpu().numpy()
        new = torch.cat(refit_cm).cpu().numpy()
        assert np.array_equal(old, expected), (name, key)
        dense.npwrite(dest, cm=new.astype("uint16"), verified=len(old))
        print(
            time.ctime(),
            name,
            key,
            "verified",
            len(old),
            "frozen",
            round(dense.score(old[:, None]), 4),
            "refit",
            round(dense.score(new[:, None]), 4),
            flush=True,
        )


if __name__ == "__main__":
    setup()
    pets.manifest, pets.out = onset_data.MANIFEST, onset_data.ARCHIVE
    assert onset_data.digest(pets.out) == onset.PETS_SHA
    for checkpoint in ("base", "small"):
        run(checkpoint)
