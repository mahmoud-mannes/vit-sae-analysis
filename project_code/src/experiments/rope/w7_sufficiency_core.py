"""Selective intact SAE contribution transfer into the no-patch-PE residual."""
from contextlib import contextmanager
from types import MethodType

import torch

from experiments.rope import w7_decomposition_core as core
from experiments.rope import w7_dense_ape as dense


def transfer(x, target, sae, features, n_prefix, shuffled=False, seed=0):
    """Replace selected decoder contributions, preserving the recipient residual."""
    patches = x[:, n_prefix:]
    if target.ndim != 3 or target.shape[:2] != patches.shape[:2] or target.shape[-1] != len(features):
        raise ValueError(f"donor selected shape {target.shape} incompatible with recipient {patches.shape} and {len(features)} features")
    z = sae._apply_sparsity(sae.preactivation(patches))
    current = z.index_select(-1, features)
    if shuffled:
        target = target.index_select(1, core.permutation(target.shape[1], seed, target.device))
    # SAE.decode is linear plus bias. The bias cancels in the difference.
    delta = (target - current) @ sae.W_dec.index_select(0, features)
    result = x.clone()
    result[:, n_prefix:] += delta
    return result, delta


class _DonorCaptured(Exception):
    pass


@contextmanager
def paired_restore(backbone, sae, indices, shuffled=False, seed=0, norms=None, donor_state=None):
    """Pair each actual input batch with its intact donor, stopping donor at block 2.

    The dense suite calls model.forward once per features batch. The donor stops
    before the final feature tap, so that tap sees only the recipient output.
    """
    model = backbone.model
    block = backbone.blocks[dense.w7.SAE_LAYER]
    features = torch.as_tensor(indices, dtype=torch.long, device=backbone.device)
    if features.ndim != 1 or not len(features) or len(features.unique()) != len(features):
        raise ValueError("restoration features must be nonempty and unique")
    original = model.forward
    had_forward = "forward" in model.__dict__
    previous = model.__dict__.get("forward")

    def wrapped(_model, *args, **kwargs):
        donor = []

        def capture(_module, inputs):
            x = inputs[0][:, backbone.n_prefix:]
            z = sae._apply_sparsity(sae.preactivation(x))
            donor.append(z.index_select(-1, features).detach().clone())
            raise _DonorCaptured()

        if donor_state is not None: donor_state["active"] = True
        handle = block.register_forward_pre_hook(capture)
        try:
            try:
                original(*args, **kwargs)
            except _DonorCaptured:
                pass
        finally:
            handle.remove()
            if donor_state is not None: donor_state["active"] = False
        if len(donor) != 1:
            raise RuntimeError(f"expected one block-2 donor capture, got {len(donor)}")

        def edit(_module, inputs):
            result, delta = transfer(inputs[0], donor[0], sae, features, backbone.n_prefix, shuffled, seed)
            if norms is not None:
                norms["sum_squared"] += float(delta.float().square().sum())
                norms["patches"] += delta.shape[0] * delta.shape[1]
            return (result,) + tuple(inputs[1:])

        with core.patch_pe(model, backbone.source, backbone.n_prefix, "zero"):
            handle = block.register_forward_pre_hook(edit)
            try:
                return original(*args, **kwargs)
            finally:
                handle.remove()

    model.forward = MethodType(wrapped, model)
    try:
        yield
    finally:
        if had_forward:
            model.forward = previous
        else:
            del model.forward
