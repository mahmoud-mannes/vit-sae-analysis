"""Streaming patch-error means and reversible W7 interventions."""
from contextlib import contextmanager
from types import MethodType

import torch


class ErrorMeans:
    def __init__(self):
        self.total = None
        self.n = 0

    def update(self, error):
        if error.ndim != 3 or not len(error):
            raise ValueError("expected nonempty [images, patches, channels] errors")
        value = error.detach().float().sum(0)
        if self.total is not None and self.total.shape != value.shape:
            raise ValueError("patch grid changed during calibration")
        self.total = value if self.total is None else self.total + value
        self.n += len(error)

    def finish(self):
        if not self.n:
            raise ValueError("no calibration images")
        position = self.total / self.n
        mu = position.mean(0, keepdim=True)
        return mu, position - mu


def donor_indices(n, group, device):
    if group < 1 or n % group or n // group < 2:
        raise ValueError(f"donor control needs >=2 complete source groups, got n={n}, group={group}")
    return torch.arange(n, device=device).reshape(-1, group).roll(1, 0).reshape(-1)


def permutation(n, seed, device):
    return torch.randperm(n, generator=torch.Generator().manual_seed(seed)).to(device)


def correction(error, means, mode, group=1, seed=0):
    if mode == "none":
        return torch.zeros_like(error)
    if mode == "full":
        return error
    if mode == "error_perm":
        return error.index_select(1, permutation(error.shape[1], seed, error.device))
    mu, pos = (v.to(device=error.device, dtype=error.dtype) for v in means)
    if tuple(pos.shape) != tuple(error.shape[1:]):
        raise ValueError(f"calibration grid {pos.shape} != evaluation grid {error.shape[1:]}")
    if mode == "global":
        value = mu
    elif mode == "image":
        value = error.mean(1, keepdim=True)
    elif mode == "other_image":
        value = error.mean(1, keepdim=True).index_select(0, donor_indices(len(error), group, error.device))
    elif mode == "position":
        value = mu + pos
    elif mode == "position_perm":
        value = mu + pos.index_select(0, permutation(len(pos), seed, error.device))
    elif mode == "image_position":
        value = error.mean(1, keepdim=True) + pos
    else:
        raise ValueError(f"unknown correction {mode}")
    return value.expand_as(error)


class DecomposedEdit:
    def __init__(self, block, sae, features, n_prefix, means, mode, group=1, seed=0):
        self.block, self.sae, self.features = block, sae, features
        self.n_prefix, self.means, self.mode = n_prefix, means, mode
        self.group, self.seed = group, seed

    def __enter__(self):
        def edit(_module, inputs):
            x = inputs[0]
            z = self.sae._apply_sparsity(self.sae.preactivation(x))
            original = self.sae.decode(z)
            edited = z.clone()
            edited[:, :, self.features] = 0
            result = self.sae.decode(edited).clone()
            error = x - original
            p = self.n_prefix
            result[:, :p] += error[:, :p]
            result[:, p:] += correction(error[:, p:], self.means, self.mode, self.group, self.seed)
            return (result,) + tuple(inputs[1:])
        self.handle = self.block.register_forward_pre_hook(edit)
        return self

    def __exit__(self, *exc):
        self.handle.remove()


@contextmanager
def patch_pe(model, source, n_prefix, mode, seed=0):
    if mode not in {"mean", "centered", "zero", "perm"}:
        raise ValueError(mode)

    def transform(output, pe):
        patches = pe[:, n_prefix:]
        mean = patches.mean(1, keepdim=True)
        if mode == "mean":
            replacement = mean
        elif mode == "centered":
            replacement = patches - mean
        elif mode == "zero":
            replacement = torch.zeros_like(patches)
        else:
            replacement = patches.index_select(1, permutation(patches.shape[1], seed, patches.device))
        return torch.cat((output[:, :n_prefix], output[:, n_prefix:] - patches + replacement), dim=1)

    if source == "transformers":
        embeddings = model.vit.embeddings

        def hook(module, args, kwargs, output):
            pixels = args[0] if args else kwargs.get("pixel_values")
            if pixels is None:
                raise RuntimeError("HF embeddings did not receive pixel_values")
            h, w = pixels.shape[-2:]
            pe = module.position_embeddings
            if h != w or output.shape[1] != pe.shape[1]:
                pe = module.interpolate_pos_encoding(output, h, w)
            return transform(output, pe)

        handle = embeddings.register_forward_hook(hook, with_kwargs=True)
        try:
            yield
        finally:
            handle.remove()
    else:
        original = model._pos_embed
        had_override = "_pos_embed" in model.__dict__
        previous = model.__dict__.get("_pos_embed")

        def wrapped(_model, x):
            return transform(original(x), original(torch.zeros_like(x)))

        model._pos_embed = MethodType(wrapped, model)
        try:
            yield
        finally:
            if had_override:
                model._pos_embed = previous
            else:
                del model._pos_embed
