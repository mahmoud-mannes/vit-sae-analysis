"""Factor conditional patch attention while keeping the input grid and CLS mass fixed."""
from contextlib import contextmanager
from functools import partial
from unittest.mock import patch

import torch
from timm.layers import apply_rot_embed_cat as rotate

import intervene


def region(name, size=14):
    """Return a query x key mask. A random partition matches the radius-2 count."""
    index = torch.arange(size * size)
    y, x = index // size, index % size
    d2 = (y[:, None] - y).square() + (x[:, None] - x).square()
    if name == "random":
        ranks = torch.rand(d2.shape, generator=torch.Generator().manual_seed(625301))
        ranks.fill_diagonal_(-1)
        order = ranks.argsort(dim=1).argsort(dim=1)
        return order < (d2 <= 4).sum(1, keepdim=True)
    if name not in ("r1", "r2", "r4"):
        raise ValueError(name)
    return d2 <= int(name[1:])**2


def combine(clean, off, near, code):
    """Bits 1, 2 and 4 restore allocation, local choice and distant choice."""
    allocation = (clean if code & 1 else off).softmax(-1)
    mass = allocation.masked_fill(~near, 0).sum(-1, keepdim=True)
    local = (clean if code & 2 else off).masked_fill(~near, -torch.inf).softmax(-1)
    far = (clean if code & 4 else off).masked_fill(near, -torch.inf).softmax(-1)
    return mass * local + (1 - mass) * far


def partitioned(attn, q0, k0, v, rope, axis, delta, mode, permutation, *, near, code):
    assert axis == "row" and mode == "partition"
    _, active = intervene.parameters(rope, axis, 1)
    q = rotate(q0[:, :, 1:], rope) * attn.scale
    k = rotate(k0[:, :, 1:], rope)
    qr = torch.where(active, q0[:, :, 1:] * attn.scale, q)
    kr = torch.where(active, k0[:, :, 1:], k)
    clean = q @ k.transpose(-1, -2)
    off = qr @ kr.transpose(-1, -2)
    c = q @ k0[:, :, :1].transpose(-1, -2)
    z = clean.logsumexp(-1, keepdim=True)
    mix = combine(clean, off, near, code) @ v[:, :, 1:]
    return mix + (c-z).sigmoid() * (v[:, :, :1] - mix), None


@contextmanager
def replace(m, heads, near, code):
    fn = partial(partitioned, near=near, code=code)
    with patch.object(intervene, "components", fn), intervene.edit(m, heads, "partition"):
        yield
