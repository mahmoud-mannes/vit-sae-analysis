"""Separate the finite patch layout, direct CLS phases and patch-score terms."""

from contextlib import ExitStack, contextmanager
from functools import partial
from unittest.mock import patch

import torch
from recovery_common import embed
from intervene import early
from rb7_eval import routing
from timm.layers import apply_rot_embed_cat as rotate
from torch.nn.functional import scaled_dot_product_attention as sdpa

# Square-distance mean (D), orientation within a radius (A), remaining
# input-dependent change (X). Only patch choice is changed in these arms.
SUBSETS = ("d", "a", "x", "da", "dx", "ax")
EXTRA = (*SUBSETS, "fixed_only", "mz", "cr", "c", "z")


def split_bias(prior, side):
    i = torch.arange(side * side, device=prior.device)
    pos = torch.stack((i // side, i % side), 1)
    diff = pos[:, None] - pos[None, :]
    sq = diff.square().sum(-1)
    radial = torch.empty_like(prior)
    for d in sq.unique():
        radial[..., sq == d] = prior[..., sq == d].mean(-1, keepdim=True)
    return radial, prior - radial


def means(m, data):
    sums = {i: 0 for i in range(6, 11)}
    count = 0
    for x, _ in data:
        z, r = embed(m, x)
        count += len(z) * len(r)
        z = early(m, z, r, True)
        for i, previous in sums.items():
            block = m.blocks[i]
            a = block.attn
            q, k, _ = (
                a.qkv(block.norm1(z))
                .reshape(len(z), len(r) + 1, 3, a.num_heads, -1)
                .permute(2, 0, 3, 1, 4)
            )
            pair = torch.stack([a.q_norm(q)[:, :, 1:], a.k_norm(k)[:, :, 1:]])
            sums[i] = previous + pair.sum((1, 3), dtype=torch.float64)
            z = block(z, rope=r)
    assert count == 512 * 196
    return {i: (v / count).float()[:, None, :, None, :] for i, v in sums.items()}, r


def tables(m, pairs, r):
    result = {}
    for i, (q, k) in pairs.items():
        q = q * m.blocks[i].attn.scale
        base = rotate(q, r) @ rotate(k, r).transpose(-2, -1) - q @ k.transpose(-2, -1)
        d, a = split_bias(base, 14)
        torch.testing.assert_close(d + a, base, atol=1e-5, rtol=1e-5)
        result[i] = (d, a)
    return result


def custom(q, k, v, r, mode, table=None):
    # The caller supplies unscaled Q, as in the native SDPA call.
    scale = q.shape[-1] ** -0.5
    qc, kc = q[:, :, :1], k[:, :, :1]
    u, w = q[:, :, 1:], k[:, :, 1:]
    ru, rw = rotate(u, r), rotate(w, r)
    p = (u * scale) @ w.transpose(-2, -1)
    rotated = (ru * scale) @ rw.transpose(-2, -1)
    if mode in ("mz", "cr", "c", "z"):
        C, Z, R, M = ("c" in mode, "z" in mode, "r" in mode, "m" in mode)
        score = rotated if M else p
    else:
        if mode not in (*SUBSETS, "dax", "fixed_only"):
            raise ValueError(mode)
        C = Z = R = mode != "fixed_only"
        d, a = table
        code = mode if mode != "fixed_only" else "da"
        score = p
        if "d" in code:
            score = score + d
        if "a" in code:
            score = score + a
        if "x" in code:
            score = score + (rotated - p - d - a)
    c = ((ru if C else u) * scale) @ kc.transpose(-1, -2)
    z = (rotated if Z else p).logsumexp(-1, keepdim=True)
    mix = score.softmax(-1) @ v[:, :, 1:]
    patches = torch.lerp(mix, v[:, :, :1], (c - z).sigmoid())
    cls = sdpa(qc, torch.cat((kc, rw if R else w), 2), v)
    return torch.cat((cls, patches), 2)


def shift_phase(r, offset):
    # Rows and columns use disjoint pairs of channels. Signed offsets
    # extrapolate the original sine/cosine table, without moving a token.
    sn, cs = r[[14, 1]].chunk(2, -1)
    theta = offset.to(r) @ torch.atan2(sn, cs)
    return torch.cat((theta.sin(), theta.cos()), -1)[:, None, None, :]


def shifted(q, k, v, r, offset, global_shift=False):
    phase = shift_phase(r, offset)

    def apply(t):
        patch = rotate(t[:, :, 1:], r)
        if global_shift:
            patch = rotate(patch, phase)
        return torch.cat((rotate(t[:, :, :1], phase), patch), 2)

    return sdpa(apply(q), apply(k), v)


def override(
    a, x, rope=None, attn_mask=None, is_causal=False, *, mode, table, delta, **kwargs
):
    assert (
        attn_mask is None and not is_causal and not kwargs and rope.shape == (196, 128)
    )
    b, n, d = x.shape
    q, k, v = (
        a.qkv(x)
        .reshape(b, n, 3, a.num_heads, a.head_dim)
        .permute(2, 0, 3, 1, 4)
        .unbind(0)
    )
    q, k = a.q_norm(q), a.k_norm(k)
    if mode in ("shift", "global"):
        y = shifted(q, k, v, rope, delta.repeat(b // 4, 1), mode == "global")
    else:
        y = custom(q, k, v, rope, mode, table)
    return a.proj_drop(a.proj(a.norm(y.transpose(1, 2).reshape(b, n, d))))


@contextmanager
def change(m, name, mode, lookup=None, delta=None):
    """Scope to the normalized input to block 11, the only readout here."""
    with ExitStack() as stack:
        stack.enter_context(routing(m, name, "clean", window="recover"))
        for i in range(6, 11):
            a = m.blocks[i].attn
            assert "forward" not in vars(a)
            fn = partial(
                override,
                a,
                mode=mode,
                table=None if lookup is None else lookup[i],
                delta=delta,
            )
            stack.enter_context(patch.object(a, "forward", fn))
        yield
