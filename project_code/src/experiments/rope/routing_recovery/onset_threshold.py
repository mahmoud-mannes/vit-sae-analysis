"""Fit a single foreground cutoff on trainval. Never use test pixels to select it."""

import json
import time

import numpy as np
import torch
import torch.nn.functional as F

import dense
import intervene
import onset
import onset_data
import pets
from recovery_common import ROOT, check, embed, model, provenance, save, setup
from onset_eval import rope_condition

KEYS = ("normal", "off", "from_4", "from_5", "from_6", "edit_6_m", "edit_6_cz")


def choose_threshold(scores, foreground):
    """A pixel is positive iff score > threshold. Tied pixels must move together."""
    assert scores.ndim == foreground.ndim == 1 and len(scores) == len(foreground)
    assert torch.isfinite(scores).all() and len(scores) < 2**31
    values, order = torch.sort(scores)
    positives = foreground[order].cumsum(0, dtype=torch.int32)
    n_pos = positives[-1].item()
    n_neg = len(values) - n_pos
    assert min(n_pos, n_neg) > 0
    # Include the predict-all-positive endpoint. Bound memory with chunks.
    best = 50 * n_pos / len(values)
    threshold = torch.nextafter(values[0], values.new_tensor(-torch.inf)).item()
    for start in range(0, len(values), 2**21):
        end = min(start + 2**21, len(values))
        fn = positives[start:end].double()
        tn = (
            torch.arange(start + 1, end + 1, dtype=torch.float64, device=fn.device) - fn
        )
        objective = 50 * ((n_pos - fn) / (len(values) - tn) + tn / (n_neg + fn))
        stop = min(end, len(values) - 1)
        same = values[start:stop] == values[start + 1 : stop + 1]
        objective[: len(same)].masked_fill_(same, -1)
        score, idx = objective.max(0)
        if score.item() > best:
            best, threshold = score.item(), values[start + idx.item()].item()
    return threshold, best


def predictions(m, head, data):
    w, b = head
    for x, y in data:
        z, r = embed(m, x)
        f = intervene.late(m, intervene.early(m, z, r, False), r, True)
        logits = (f @ w + b).view(-1, 1, 14, 14)
        yield (
            F.interpolate(logits, size=224, mode="bilinear", align_corners=False)[:, 0],
            y,
        )


def counts(scores, y, cutoff):
    labels = 2 * (y == 1).long() + (scores > cutoff).long()
    labels[y == 3] = 4
    out = torch.zeros(len(y), 5, dtype=torch.int64, device=y.device)
    labels = labels.flatten(1)
    return out.scatter_add_(1, labels, torch.ones_like(labels))[:, :4]


@torch.no_grad()
def run(name):
    previous = ROOT / "onset" / name
    out = ROOT / "onset_threshold" / name
    source = provenance(
        [
            *onset.SOURCES,
            "onset_threshold.py",
            "onset_eval.py",
            "rb7_eval.py",
            "ONSET_THRESHOLD.md",
            str(previous / "head.npz"),
            *(str(previous / f"{k}.npz") for k in KEYS),
        ]
    )
    if (out / "sources.json").exists():
        assert json.loads((out / "sources.json").read_text()) == source
    save(out / "sources.json", source)
    m, _ = model(name)
    head = dense.fit(m, previous)
    train, test = [list(dense.dataset(m, k, 224)) for k in ("train", "test")]
    for key in KEYS:
        check()
        path = out / f"{key}.npz"
        if path.exists():
            continue
        with rope_condition(m, name, key):
            x, y = [], []
            for logits, mask in predictions(m, head, train):
                valid = mask != 3
                x.append(logits[valid])
                y.append(mask[valid] == 1)
            cutoff, best = choose_threshold(torch.cat(x), torch.cat(y))
            del x, y
            frozen, calibrated = [], []
            for logits, mask in predictions(m, head, test):
                frozen.append(counts(logits, mask, 0))
                calibrated.append(counts(logits, mask, cutoff))
        cm = torch.cat(calibrated).cpu().numpy()
        with np.load(previous / f"{key}.npz") as original:
            assert np.array_equal(torch.cat(frozen).cpu().numpy(), original["cm"])
        dense.npwrite(path, cm=cm.astype("uint16"), cutoff=cutoff, train_miou=best)
        print(
            time.ctime(),
            name,
            key,
            "cutoff",
            cutoff,
            "train",
            best,
            "test",
            dense.score(cm[:, None]),
            flush=True,
        )


if __name__ == "__main__":
    setup()
    pets.manifest, pets.out = onset_data.MANIFEST, onset_data.ARCHIVE
    assert onset_data.digest(pets.out) == onset.PETS_SHA
    for checkpoint in ("base", "small"):
        run(checkpoint)
