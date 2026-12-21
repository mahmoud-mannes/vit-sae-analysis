"""Independent forward-pass check and extension of the RoPE window."""

import hashlib
import json
from contextlib import ExitStack, contextmanager
from functools import partial
from unittest.mock import patch

import dense
import numpy as np
import onset
import onset_data
import pets
import pyarrow.parquet as pq
import torch
from recovery_common import ROOT, check, images, model, provenance, save, setup
from rb7_eval import _early_off
from window_edit import ARMS, forward, window


@contextmanager
def through_last(m, name, arm):
    """Apply both-axis edits to all attention heads after block 5."""
    with ExitStack() as stack:
        stack.enter_context(window(m, name, arm))
        for block in m.blocks[9:]:
            if arm == "off":
                stack.enter_context(
                    block.register_forward_pre_hook(_early_off, with_kwargs=True)
                )
            elif arm != "mgr":
                a = block.attn
                if "forward" in vars(a):
                    raise RuntimeError("Attention already overridden")
                fn = partial(forward, a, heads=list(range(a.num_heads)), arm=arm)
                stack.enter_context(patch.object(a, "forward", fn))
        yield m


def overlap():
    table = pq.ParquetFile("inputs/val.parquet")
    hashes = []
    labels = []
    for batch in table.iter_batches(batch_size=512):
        for row in batch.to_pylist():
            hashes.append(hashlib.sha256(row["image"]["bytes"]).digest())
            labels.append(row["label"])
        if len(hashes) >= 20096:
            break
    fresh = set(hashes[16000:20096])
    save(
        ROOT / "window_check" / "sample.json",
        {
            "unique": len(fresh),
            "overlap": len(fresh & set(hashes[:16000])),
            "classes": len(set(labels[16000:20096])),
        },
    )


@torch.no_grad()
def run(name):
    folder = ROOT / "window_check" / name
    original = ROOT / "window" / name
    deps = json.loads((original / "sources.json").read_text())
    assert deps == provenance(deps)
    src = provenance(
        [
            *deps,
            "window_check.py",
            "WINDOW_CHECK.md",
            str(original / "head.npz"),
            *(str(original / (a + ".npz")) for a in ARMS),
        ]
    )
    stamp = folder / "sources.json"
    if stamp.exists():
        assert src == json.loads(stamp.read_text())
    save(stamp, src)
    m, tf = model(name)
    head = dense.fit(m, original)
    data = list(dense.dataset(m, "test", 224))
    held = images(tf, 16000, 4096, 64)
    for length, context in (("short", window), ("long", through_last)):
        for arm in ARMS:
            check()
            path = folder / f"{length}_{arm}.npz"
            if path.exists():
                continue
            feats = []

            def capture(module, args, out, feats=feats):
                feats.append(out[:, 1:])

            with context(m, name, arm):
                cm = []
                with m.blocks[11].norm1.register_forward_hook(capture):
                    for x, y in data:
                        m(x.cuda())
                        assert len(feats) == 1
                        cm.append(dense.counts(feats.pop(), *head, y).sum(1))
                counts = torch.cat(cm).cpu().numpy().astype("uint16")
                if length == "short":
                    with np.load(original / (arm + ".npz")) as old:
                        np.testing.assert_array_equal(counts, old["cm"])
                correct = torch.cat(
                    [m(x.cuda()).argmax(-1).cpu() == y for x, y in held]
                ).numpy()
            dense.npwrite(path, cm=counts, correct=correct)
            print(
                name,
                length,
                arm,
                round(dense.score(counts[:, None]), 4),
                round(100 * correct.mean(), 3),
                flush=True,
            )


if __name__ == "__main__":
    setup()
    pets.manifest, pets.out = onset_data.MANIFEST, onset_data.ARCHIVE
    assert onset_data.digest(pets.out) == onset.PETS_SHA
    overlap()
    for name in ("base", "small"):
        run(name)
