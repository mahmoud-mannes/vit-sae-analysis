"""Isolate reads by CLS in blocks 9–11 with the patch trajectory held fixed."""
from contextlib import ExitStack
from dataclasses import dataclass

import torch
from timm.layers import apply_rot_embed_cat
from torch.nn.functional import scaled_dot_product_attention as sdpa

from .attention import qkv
from .slot_swap import forward

SOURCES = ("baseline", "window", "none", "patches")
ARMS = ("identity", "permute_pairs", "permute_phase", "no_phase", "keys", "values",
        "means", "joint", "project", "random", "project_joint", "random_joint")
TRANSFORMS = ("raw", "means", "project", "random")


def trajectories(model, x):
    """Block 8 endpoints. P starts from the same CLS as none."""
    a, rope, pred_a = forward(model, x, "window")
    b, _, pred_b = forward(model, x, "none")
    full, _, pred_full = forward(model, x, "baseline")
    return rope, {"baseline": (full, pred_full), "window": (a, pred_a),
                  "none": (b, pred_b), "patches": (torch.cat((b[:, :1], a[:, 1:]), 1), None)}


def trace(model, state, rope, expected=None):
    patch_inputs = []

    def tap(module, inputs):
        patch_inputs.append(inputs[0][:, 1:].contiguous())

    with ExitStack() as stack:
        for b in model.blocks[9:]:
            stack.enter_context(b.attn.register_forward_pre_hook(tap))
            state = b(state, rope=rope)
    if len(patch_inputs) != 3:
        raise ValueError("Expected three late reads")
    logits = model.forward_head(model.norm(state))
    if expected is not None:
        torch.testing.assert_close(logits.argmax(-1), expected, atol=0, rtol=0)
    return patch_inputs, logits


@dataclass
class Edit:
    mean: torch.Tensor
    basis: torch.Tensor
    random: torch.Tensor

    def apply(self, x, arm):
        if arm == "raw":
            return x
        y = x - self.mean
        if arm != "means":
            u = {"project": self.basis, "random": self.random}[arm]
            y = y - (y @ u) @ u.T
        return y + self.mean.mean(0)


def fit_edit(x, seed):
    mu = x.mean(0, dtype=torch.float64)
    _, s, vh = torch.linalg.svd(mu - mu.mean(0), full_matrices=False)
    energy = s.square().cumsum(0)
    rank = 1 + int((energy < .99 * energy[-1]).sum())
    g = torch.Generator(device="cpu").manual_seed(seed)
    random = torch.linalg.qr(torch.randn(x.shape[-1], rank, generator=g, dtype=torch.float64)).Q
    return Edit(mu.to(x), vh[:rank].T.contiguous().to(x), random.to(x))


def pairs(attn, x, edit, rope, perm):
    """Project the patch stream once per transformation. Only CLS uses these pairs."""
    _, k, v = qkv(attn, x)
    rk = apply_rot_embed_cat(k, rope)
    yield "identity", rk, v
    yield "permute_pairs", rk[:, :, perm], v[:, :, perm]
    yield "permute_phase", apply_rot_embed_cat(k, rope[perm]), v
    yield "no_phase", k, v
    for mode in TRANSFORMS[1:]:
        _, key, value = qkv(attn, edit.apply(x, mode))
        rotated = apply_rot_embed_cat(key, rope)
        if mode == "means":
            yield "keys", rotated, v
            yield "values", rk, value
        yield mode, rotated, value
        yield "joint" if mode == "means" else mode + "_joint", key, value


def update(block, cls, keys, values):
    a = block.attn
    q, self_key, self_value = qkv(a, block.norm1(cls))
    out = sdpa(q, torch.cat((self_key, keys), 2), torch.cat((self_value, values), 2))
    out = a.proj_drop(a.proj(a.norm(out.transpose(1, 2).flatten(2))))
    if block.gamma_1 is not None:
        out = out * block.gamma_1
    cls = cls + block.drop_path1(out)
    out = block.mlp(block.norm2(cls))
    if block.gamma_2 is not None:
        out = out * block.gamma_2
    return cls + block.drop_path2(out)


def replay(model, state, inputs, edits, rope, perm):
    if len(inputs) != 3 or len(edits) != 3 or rope.shape != (196, 128):
        raise ValueError("Expected three late reads at 224 px")
    streams = dict.fromkeys(ARMS, state[:, :1])
    for block, x, edit in zip(model.blocks[9:], inputs, edits):
        for arm, k, v in pairs(block.attn, x, edit, rope, perm):
            streams[arm] = update(block, streams[arm], k, v)
    # The Naver classifier reads only token zero.
    return {arm: model.forward_head(model.norm(cls)) for arm, cls in streams.items()}
