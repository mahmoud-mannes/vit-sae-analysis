"""Recalibrate and repeat the vertical experiments with a blank middle control."""
from pathlib import Path
from unittest.mock import patch

import torch

from ..run import save_json
from . import core, placement
from .probe import HERE, main, manifest

original_sites = core.sites


def middle_sites(band, device):
    if band == "outer":
        return original_sites(band, device)
    if band != "inner":
        raise ValueError(band)
    # The runner uses the same site selector for perturbation and donation.
    idx = torch.arange(196, device=device)
    row, col = idx // 14, idx % 14
    near = torch.minimum(col, 13 - col)
    mask = ((row >= 4) & (row <= 9) & ((near == 1) | (near == 2))) | (
        ((row == 3) | (row == 10)) & (near == 2)
    )
    return idx[mask]


def validate():
    outer, middle = [middle_sites(k, "cpu") for k in ("outer", "inner")]
    pair = placement.images(torch.ones(1, 3, 224, 224), 0)
    grid = pair.unfold(2, 16, 16).unfold(3, 16, 16).flatten(2, 3)
    if len(outer) != 28 or len(middle) != 28 or torch.isin(outer, middle).any():
        raise ValueError("Unequal or overlapping control")
    if grid[:, :, torch.cat([outer, middle])].count_nonzero():
        raise ValueError("Edited patches overlap content")
    return {"outer": outer.tolist(), "inner": middle.tolist()}


def run(name, work, output):
    sites = validate()
    parent = output / name
    save_json(parent / "sites.json", sites)

    def revised(folder, ref, stage, files):
        extra = [Path(__file__), HERE / "REVISION.md", parent / "sites.json"]
        return manifest(folder, ref, "middle_" + stage, [*files, *extra])

    # Keep the original, independently replayable adjacent-row code unchanged.
    with (
        patch.object(core, "sites", middle_sites),
        patch.object(placement, "sites", middle_sites),
        patch.object(placement, "manifest", revised),
    ):
        placement.run(name, work, output)


if __name__ == "__main__":
    main(run)
