"""Use the validated edits with an external frozen evaluator (standalone script imports)."""

from contextlib import ExitStack, contextmanager
from functools import partial
from unittest.mock import patch

import torch

from recovery_common import TOP
from intervene import forward


def _early_off(module, args, kwargs):
    if len(args) != 1 or kwargs.get("rope") is None:
        raise RuntimeError("Expected timm EvaBlock with a rope keyword argument")
    return args, {**kwargs, "rope": None}


def _check_input(module, args):
    x = args[0]
    grid = x.shape[1] - 1
    if grid < 4 or int(grid**0.5) ** 2 != grid:
        raise ValueError(
            "This experiment requires a square grid of at least 2 by 2 patches"
        )
    if (
        module.training
        or x.dtype != torch.float32
        or torch.is_autocast_enabled(x.device.type)
    ):
        raise ValueError("Use an eval-mode float32 backbone with autocast disabled")


@contextmanager
def routing(model, checkpoint, arm, window="recover", axis="row"):
    """Scope an RB-7 intervention to ordinary model calls, preserving the caller's readout.

    checkpoint is 'small' or 'base'. Use clean/none/m/cz/czm for the unedited
    window, axis-disabled, patch mixture, CLS mass or identity check. The context
    is for eager, single-threaded inference with the two Naver models only.
    """
    if checkpoint not in TOP or window not in ("intact", "recover"):
        raise ValueError((checkpoint, window))
    if arm not in ("clean", "none", "m", "cz", "czm") or axis not in ("row", "col"):
        raise ValueError((arm, axis))
    expected = f"vit_{checkpoint}_patch16_rope_224"
    if model.pretrained_cfg.get("architecture") != expected:
        raise ValueError(f"Expected the {expected} Naver checkpoint")
    if model.training or model.num_prefix_tokens != 1 or len(model.blocks) != 12:
        raise ValueError("Expected a 12-block eval-mode backbone with one prefix token")
    if any(
        b.attn.qkv is None
        or getattr(b.attn, "q_bias", None) is not None
        or b.attn.head_dim != 64
        or b.attn.gate is not None
        or b.attn.rotate_half
        for b in model.blocks
    ):
        raise ValueError("Unexpected attention implementation")
    if getattr(model, "_rb7_edit_active", False):
        raise RuntimeError("Nested routing contexts are unsupported")
    with ExitStack() as scope:
        scope.enter_context(patch.object(model, "_rb7_edit_active", True, create=True))
        handle = model.blocks[0].register_forward_pre_hook(_check_input)
        scope.callback(handle.remove)
        if window == "recover":
            for block in model.blocks[:6]:
                handle = block.register_forward_pre_hook(_early_off, with_kwargs=True)
                scope.callback(handle.remove)
        if arm != "clean":
            for i, heads in TOP[checkpoint].items():
                attn = model.blocks[i].attn
                if "forward" in vars(attn):
                    raise RuntimeError("An attention override is already active")
                fn = partial(
                    forward,
                    attn,
                    hs=heads,
                    axis=axis,
                    delta=0,
                    mode="keep_" + arm,
                    perm=None,
                )
                scope.enter_context(patch.object(attn, "forward", fn))
        yield model
