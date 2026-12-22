"""Patch-choice edits for the W8 models, with native prefix interactions."""

from contextlib import ExitStack, contextmanager
from functools import partial
from unittest.mock import patch

import torch
from timm.layers import apply_rot_embed_cat
from torch.nn import functional as F

MODELS = {
    "naver": "vit_base_patch16_rope_224.naver_in1k",
    "small": "vit_small_patch16_rope_224.naver_in1k",
    "reg1_gap": "vit_base_patch16_rope_reg1_gap_256.sbb_in1k",
}
BLOCKS = (6, 7, 8)
LATE = tuple(range(6, 12))
ALL = tuple(range(12))
BASELINES = ("baseline", "floor", "window")
EDITS = ("none", "row", "col", "both", "scrambled", "flipped", "symmetric")
EXTENDED = ("late_none", "late_both", "intact_both")
SIDE = 14


def _check(model, name):
    if model.training or len(model.blocks) != 12 or model.num_prefix_tokens != 1:
        raise ValueError("Expected an eval-mode, 12-block model with a single prefix")
    reg = name == "reg1_gap"
    if (
        model.pretrained_cfg["architecture"] != MODELS[name].split(".")[0]
        or (model.cls_token is None) != reg
        or model.global_pool != ("avg" if reg else "token")
    ):
        raise ValueError("Backbone and prefix/pooling configuration disagree")
    if getattr(model, "_p4_active", False) or getattr(model, "_rb7_edit_active", False):
        raise RuntimeError("Do not nest recovery interventions")
    for block in model.blocks:
        a = block.attn
        if (
            a.qkv is None
            or a.head_dim != 64
            or a.num_heads != (6 if name == "small" else 12)
            or getattr(a, "gate", None) is not None
            or getattr(a, "rotate_half", False)
            or getattr(a, "num_prefix_tokens", 1) != 1
            or "forward" in vars(a)
        ):
            raise ValueError("Unexpected or already modified W8 attention")


def _inputs(module, args):
    x = args[0]
    if (
        x.shape[1:] != (3, 224, 224)
        or x.dtype != torch.float32
        or torch.is_autocast_enabled(x.device.type)
    ):
        raise ValueError("Use FP32 at 224 without autocast")


def _disable(module, args, kwargs):
    if kwargs.get("rope") is None:
        raise RuntimeError("Expected the native RoPE keyword")
    return args, {**kwargs, "rope": None}


def qkv(a, x):
    """Eva uses separate Q/V biases on reg1-gap. Naver uses fused linear bias."""
    if getattr(a, "q_bias", None) is None:
        out = a.qkv(x)
    else:
        bias = torch.cat([a.q_bias, a.k_bias, a.v_bias])
        out = (
            a.qkv(x) + bias if a.qkv_bias_separate else F.linear(x, a.qkv.weight, bias)
        )
    q, k, v = out.reshape(*x.shape[:2], 3, a.num_heads, a.head_dim).permute(
        2, 0, 3, 1, 4
    )
    return a.q_norm(q), a.k_norm(k), v


def _rotate(t, r):
    return torch.cat([t[:, :, :1], apply_rot_embed_cat(t[:, :, 1:], r)], 2)


def lookup(table, arm):
    """table[axis, head, query minus key + 13]. No changes to the token grid."""
    if arm not in EDITS[1:] or table.ndim != 3 or table.shape[::2] != (2, 27):
        raise ValueError("Expected row and column tables of 27 signed offsets")
    pos = torch.arange(SIDE**2, device=table.device)
    idx = torch.stack([pos // SIDE, pos % SIDE])
    delta = idx[:, :, None] - idx[:, None, :]
    if arm == "flipped":
        table = table.flip(-1)
    elif arm == "symmetric":
        table = (table + table.flip(-1)) * 0.5
    if arm == "scrambled":
        # Same deterministic permutation in every head. Preserve sign and zero.
        rng = torch.Generator().manual_seed(41963)
        perm = torch.cat(
            [torch.zeros(1, dtype=torch.long), torch.randperm(13, generator=rng) + 1]
        )
        delta = delta.sign() * perm.to(table.device)[delta.abs()]
    row, col = (t[:, d + 13] for t, d in zip(table, delta))
    return row if arm == "row" else col if arm == "col" else row + col


def signed_tables(q, k, rope):
    """Mean queries/keys [H,1,D]. Verify additive separability on the actual phases."""
    if rope.shape != (196, 128):
        raise ValueError("Expected the 14 by 14 RoPE table")
    # Subtract nearly equal dot products in double precision, especially at
    # zero displacement. Model forwards and the released tables stay FP32.
    q, k, rope = q.double(), k.double(), rope.double()
    q = q * (q.shape[-1] ** -0.5)
    prior = apply_rot_embed_cat(q, rope) @ apply_rot_embed_cat(k, rope).transpose(
        -2, -1
    ) - q @ k.transpose(-2, -1)
    axes = []
    for stride in (SIDE, 1):
        offsets = torch.arange(SIDE, device=q.device) * stride
        axes.append(
            torch.cat([prior[:, 0, offsets[1:]].flip(-1), prior[:, offsets, 0]], -1)
        )
    table = torch.stack(axes)
    torch.testing.assert_close(lookup(table, "both"), prior, atol=1e-5, rtol=1e-5)
    return table.float()


@torch.no_grad()
def fit_tables(model, name, batches, *, expected=512, blocks=BLOCKS, intact=False):
    """Fit only from training batches during ordinary recovery. Inputs already preprocessed."""
    sums = {}
    phases = {}
    count = 0

    def collect(i, a, args, kwargs):
        q, k, _ = qkv(a, args[0])
        x = torch.stack([t[:, :, 1:].sum((0, 2), dtype=torch.float64) for t in (q, k)])
        sums[i] = sums.get(i, 0) + x
        if i not in phases:
            phases[i] = kwargs["rope"].detach().clone()

    with (
        intervention(model, name, "baseline" if intact else "window"),
        ExitStack() as stack,
    ):
        for i in blocks:
            stack.enter_context(
                model.blocks[i].attn.register_forward_pre_hook(
                    partial(collect, i), with_kwargs=True
                )
            )
        for x in batches:
            count += len(x)
            model(x)
    if count != expected or count <= 0:
        raise ValueError(f"Expected {expected} training images, got {count}")
    return {
        i: signed_tables(
            *(sums[i][:, :, None, :] / (count * 196)).float(), phases[i]
        ).cpu()
        for i in blocks
    }


def combine(q, k, v, rope, bias, heads):
    """Keep the prefix read and the patch-to-prefix weight from ordinary attention."""
    rq, rk = _rotate(q, rope), _rotate(k, rope)
    native = F.scaled_dot_product_attention(rq, rk, v)
    scale = q.shape[-1] ** -0.5
    scores = (rq[:, heads, 1:] * scale) @ rk[:, heads].transpose(-2, -1)
    mass = scores.softmax(-1)[..., :1].contiguous()
    del scores
    choice = (q[:, heads, 1:] * scale) @ k[:, heads, 1:].transpose(-2, -1)
    if bias is not None:
        choice = choice + bias
    mixed = choice.softmax(-1) @ v[:, heads, 1:]
    native[:, heads, 1:] = torch.lerp(mixed, v[:, heads, :1], mass)
    return native


def _forward(
    a, x, rope=None, attn_mask=None, is_causal=False, *, bias, heads, **kwargs
):
    if (
        attn_mask is not None
        or is_causal
        or kwargs
        or rope is None
        or rope.shape != (196, 128)
    ):
        raise ValueError("Expected ordinary 224px W8 attention")
    y = combine(*qkv(a, x), rope, bias, heads)
    return a.proj_drop(a.proj(a.norm(y.transpose(1, 2).reshape_as(x))))


@contextmanager
def intervention(model, name, arm, tables=None, selected=None):
    """Full forward context. Unselected heads and blocks 9–11 keep native attention."""
    _check(model, name)
    if arm not in (*BASELINES, *EDITS, *EXTENDED) or (
        selected is not None and arm not in EDITS
    ):
        raise ValueError("Unknown condition or a head subset on an unedited baseline")
    blocks = (
        ALL if arm == "intact_both" else LATE if arm.startswith("late_") else BLOCKS
    )
    stop = {"baseline": 0, "floor": 12, "intact_both": 0}.get(arm, 6)
    if arm in EXTENDED:
        arm = arm.split("_", 1)[1]
    n = model.blocks[6].attn.num_heads
    eligible = {(i, h) for i in blocks for h in range(n)}
    chosen = eligible if selected is None else set(map(tuple, selected))
    if not chosen or not chosen <= eligible:
        raise ValueError("Choose heads only in 6–8")
    with ExitStack() as stack:
        stack.enter_context(patch.object(model, "_p4_active", True, create=True))
        stack.enter_context(model.register_forward_pre_hook(_inputs))
        for block in model.blocks[:stop]:
            stack.enter_context(
                block.register_forward_pre_hook(_disable, with_kwargs=True)
            )
        if arm in EDITS:
            for i in blocks:
                heads = sorted(h for b, h in chosen if b == i)
                if not heads:
                    continue
                a = model.blocks[i].attn
                bias = None
                if arm != "none":
                    if (
                        tables is None
                        or i not in tables
                        or tables[i].shape != (2, n, 27)
                        or not torch.isfinite(tables[i]).all()
                    ):
                        raise ValueError("Missing or invalid per-head tables")
                    bias = lookup(tables[i][:, heads].to(a.qkv.weight), arm)
                fn = partial(_forward, a, heads=heads, bias=bias)
                stack.enter_context(patch.object(a, "forward", fn))
        yield model
