"""Patch-content permutations before positions are assigned. No global RNG changes."""

from contextlib import contextmanager

import torch
from metrics.ssdc import SSDCAccumulator

from .protocol import SEED


@contextmanager
def shuffle_patches(model, rule="image", seed=SEED):
    if rule not in ("image", "batch"):
        raise ValueError("Shuffle rule must be image or batch")
    rng = torch.Generator(device="cpu").manual_seed(seed)
    # Match the one int64 draw for the replay DataLoader in W8.
    torch.empty((), dtype=torch.int64).random_(generator=rng)

    def permute(module, args, out):
        b, c, h, w = out.shape
        if (h, w) != (14, 14):
            raise ValueError("Only the RB-0 224px setting is supported")
        idx = torch.stack(
            [
                torch.randperm(196, generator=rng)
                for _ in range(b if rule == "image" else 1)
            ]
        ).to(out.device)
        return out.flatten(2).gather(2, idx[:, None].expand(b, c, 196)).reshape_as(out)

    with model.patch_embed.proj.register_forward_hook(permute):
        yield


@torch.no_grad()
def ssdc11(model, batches, rule="image", seed=SEED):
    acc = SSDCAccumulator(n_prefix=model.num_prefix_tokens, spatial_metric="manhattan")

    def add(module, args):
        acc.add(11, args[0].detach())

    with (
        shuffle_patches(model, rule, seed),
        model.blocks[11].attn.register_forward_pre_hook(add),
    ):
        for batch in batches:
            model(batch)
    if acc.count(11) != 1000:
        raise ValueError("Expected 1,000 SSDC inputs")
    return acc.ssdc(11)
