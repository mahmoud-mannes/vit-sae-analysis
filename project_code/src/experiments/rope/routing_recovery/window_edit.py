"""Factor RoPE into three attention decisions within blocks 6, 7 and 8."""

from contextlib import ExitStack, contextmanager
from functools import partial
from unittest.mock import patch

import torch
from recovery_common import TOP
from rb7_eval import _early_off, routing
from timm.layers import apply_rot_embed_cat as rotate
from torch.nn.functional import scaled_dot_product_attention as sdpa

BLOCKS = (6, 7, 8)
ARMS = ("off", "m", "g", "r", "mg", "mr", "gr", "mgr")


def combine(q, k, rq, rk, v, arm):
    """Return attention outputs. r governs the CLS query, g the patch-to-CLS
    mass and m the conditional distribution over patch keys. Activations
    come from this layer's actual input for both phase choices.
    """
    if arm == "off":
        return sdpa(q, k, v)
    if arm == "mgr":
        return sdpa(rq, rk, v)
    # CLS query is never rotated. Its patch keys may be.
    cls = sdpa(q[:, :, :1], rk if "r" in arm else k, v)
    if ("m" in arm) == ("g" in arm):
        a, b = (rq, rk) if "m" in arm else (q, k)
        patches = sdpa(a[:, :, 1:], b, v)
    else:
        a, b = (rq, rk) if "g" in arm else (q, k)
        logits = (a[:, :, 1:] * (a.shape[-1] ** -0.5)) @ b.transpose(-1, -2)
        alpha = logits.softmax(-1)[..., :1].contiguous()
        u, w = (rq, rk) if "m" in arm else (q, k)
        mix = sdpa(u[:, :, 1:], w[:, :, 1:], v[:, :, 1:])
        patches = torch.lerp(mix, v[:, :, :1], alpha)
    return torch.cat((cls, patches), 2)


def forward(a, x, rope=None, attn_mask=None, is_causal=False, *, heads, arm, **kw):
    assert rope is not None and attn_mask is None and not is_causal and not kw
    b, n, d = x.shape
    q, k, v = (
        a.qkv(x)
        .reshape(b, n, 3, a.num_heads, a.head_dim)
        .permute(2, 0, 3, 1, 4)
        .unbind(0)
    )
    q, k = a.q_norm(q), a.k_norm(k)
    assert a.scale == a.head_dim**-0.5
    rq = torch.cat((q[:, :, :1], rotate(q[:, :, 1:], rope)), 2)
    rk = torch.cat((k[:, :, :1], rotate(k[:, :, 1:], rope)), 2)
    if len(heads) == a.num_heads:
        y = combine(q, k, rq, rk, v, arm)
    else:
        y = sdpa(rq, rk, v)
        y[:, heads] = combine(*(t[:, heads] for t in (q, k, rq, rk, v)), arm)
    return a.proj_drop(a.proj(a.norm(y.transpose(1, 2).reshape(b, n, d))))


@contextmanager
def window(model, checkpoint, arm, selected=None, early_on=False):
    """Use all heads unless given an explicit list of (block, head) pairs.
    The complement retains RoPE. Native endpoints use unmodified attention.
    """
    if arm not in ARMS:
        raise ValueError(arm)
    n = model.blocks[6].attn.num_heads
    pairs = {(i, h) for i in BLOCKS for h in range(n)}
    if selected == "rb7":
        pairs = {(i, h) for i, heads in TOP[checkpoint].items() for h in heads}
        selected = None
    chosen = pairs if selected is None else set(map(tuple, selected))
    if not chosen or not chosen <= pairs:
        raise ValueError("Select heads from blocks 6 to 8")
    with ExitStack() as stack:
        stack.enter_context(
            routing(
                model, checkpoint, "clean", window="intact" if early_on else "recover"
            )
        )
        for i in sorted({i for i, _ in chosen}):
            hs = sorted(h for b, h in chosen if b == i)
            if not hs or arm == "mgr":
                continue
            block = model.blocks[i]
            if arm == "off" and len(hs) == n:
                stack.enter_context(
                    block.register_forward_pre_hook(_early_off, with_kwargs=True)
                )
            else:
                attn = block.attn
                if "forward" in vars(attn):
                    raise RuntimeError("Attention already overridden")
                stack.enter_context(
                    patch.object(
                        attn, "forward", partial(forward, attn, heads=hs, arm=arm)
                    )
                )
        yield model
