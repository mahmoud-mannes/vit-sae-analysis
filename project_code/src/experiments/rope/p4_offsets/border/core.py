"""Conditional patch attention, finite-grid perturbations and output matching."""

from contextlib import ExitStack, contextmanager
from functools import partial
from unittest.mock import patch

import torch
from torch.nn import functional as F

from ..attention import _check, _rotate, lookup, qkv


def sites(band, device):
    # Indices into the patch matrix (no prefix). Both arms use 28 queries.
    line = {"outer": 0, "inner": 1}[band]
    pos = torch.arange(196, device=device)
    return pos[((pos // 14) == line) | ((pos // 14) == 13 - line)]


def biases(tables, mode):
    out = {}
    for i, t in tables.items():
        b = lookup(t, "both")
        if mode == "column":
            b = lookup(t, "col")
        if mode == "zero":
            b = torch.zeros_like(b)
        out[i] = b
    return out


def reflected(t, axis):
    return lookup(
        torch.stack([x.flip(-1) if i == axis else x for i, x in enumerate(t)]), "both"
    )


def decompose(q, k, v, bias):
    # Q,K are unrotated in the tables-only condition. No table enters the gate.
    scale = q.shape[-1] ** -0.5
    prefix = F.scaled_dot_product_attention(q[:, :, :1], k, v)
    logits = (q[:, :, 1:] * scale) @ k.transpose(-1, -2)
    gate = logits.softmax(-1)[..., :1].contiguous()
    scores = logits[..., 1:]
    weights = (scores if bias is None else scores + bias).softmax(-1)
    patches = torch.lerp(weights @ v[:, :, 1:], v[:, :, :1], gate)
    return prefix, patches, gate, weights


def output(
    a, x, rope=None, attn_mask=None, is_causal=False, *, i, controller, **kwargs
):
    if attn_mask is not None or is_causal or kwargs or rope is None:
        raise RuntimeError("Expected unmasked W8 attention")
    q, k, v = qkv(a, x)
    c = controller
    if c.native:
        rq, rk = _rotate(q, rope), _rotate(k, rope)
        start, rows, mass, w = decompose(rq, rk, v, None)
    else:
        start, rows, mass, w = decompose(q, k, v, c.bias[i])
    editing = i in c.scales
    if editing:
        idx = c.idx
        if c.native:
            r = rope.reshape(14, 14, -1).flip(c.axis).reshape_as(rope)
            u, h = _rotate(q, r), _rotate(k, r)
            bias = 0
        else:
            u, h = q, k
            bias = c.rev[c.axis, i][:, idx]
        pp = (
            (u[:, :, 1:][:, :, idx] * a.head_dim**-0.5) @ h[:, :, 1:].transpose(-2, -1)
            + bias
        ).softmax(-1)
        diff = (
            torch.lerp(pp @ v[:, :, 1:], v[:, :, :1], mass[:, :, idx]) - rows[:, :, idx]
        )
        strength = c.scales[i]
        if torch.is_tensor(strength):
            strength = strength[None, :, None, None]
        delta = diff * strength
        if c.record:
            before = rows[:, :, idx].transpose(1, 2).flatten(2)
            changed = before + delta.transpose(1, 2).flatten(2)
            post = a.proj(a.norm(changed)) - a.proj(a.norm(before))
            c.collect(i, "head2", delta.square().sum(-1).mean(-1))
            c.collect(
                i, "tv", ((pp - w[:, :, idx]) * strength).abs().sum(-1).mean(-1) / 2
            )
            c.collect(i, "project2", post.square().sum(-1).mean(-1))
            residual = (
                post
                if getattr(c.m.blocks[i], "gamma_1", None) is None
                else post * c.m.blocks[i].gamma_1
            )
            c.collect(i, "residual2", residual.square().sum(-1).mean(-1))
        rows[:, :, idx] += delta
    y = torch.cat((start, rows), dim=2).transpose(1, 2).flatten(2)
    return a.proj_drop(a.proj(a.norm(y)))


class Controller:
    """No changes to the model outside scope. Use one controller per forward stream."""

    def __init__(self, m, name, tables, mode):
        _check(m, name)
        if mode not in ("tables", "zero", "column", "native"):
            raise ValueError(mode)
        if getattr(m, "pos_embed", None) is not None:
            raise ValueError("Expected no absolute embedding")
        self.m = m
        self.native = mode == "native"
        self.bias = {} if self.native else biases(tables, mode)
        self.rev = (
            {}
            if self.native
            else {(a, i): reflected(tables[i], a) for i in [6, 7, 8] for a in [0, 1]}
        )
        self.edit()

    def edit(self, band="all", axis=0, scales=None, record=False):
        self.idx = (
            slice(None)
            if band == "all"
            else sites(band, next(self.m.parameters()).device)
        )
        self.scales = {} if scales is None else scales
        self.record = record
        self.axis = axis
        self.stats = {}

    def collect(self, i, key, t):
        self.stats.setdefault((i, key), []).append(t.detach())

    @contextmanager
    def active(self):
        with ExitStack() as stack:
            for i, b in enumerate(self.m.blocks):
                if self.native and i not in (6, 7, 8):
                    continue
                stack.enter_context(
                    patch.object(
                        b.attn, "forward", partial(output, b.attn, i=i, controller=self)
                    )
                )
            yield self

    def metrics(self):
        return {
            f"{key}_{i}": torch.cat(values).cpu().numpy()
            for (i, key), values in self.stats.items()
        }


def match(first, second):
    """Scales can only attenuate, including for a zero-change head."""
    pair = torch.stack((first, second))
    return pair.amin(0) / pair.clamp_min(1e-20)


def replace(z, donor, idx, scale=1.0):
    out = z.clone()
    out[:, idx + 1] = torch.lerp(z[:, idx + 1], donor[:, idx + 1], scale)
    return out
