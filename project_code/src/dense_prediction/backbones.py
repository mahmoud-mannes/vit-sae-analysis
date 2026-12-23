"""The ten backbones, one place to read them, and the position-removal conditions."""

from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.nn as nn

from main.load_models import get_vit_blocks, load_ape, load_ape_timm, load_rope

from .pets import PATCH, SIZE

# Keys as in the RB runs.
MODELS = {
    "naver": ("vit_base_patch16_rope_224.naver_in1k", "rope"),
    "small": ("vit_small_patch16_rope_224.naver_in1k", "rope"),
    "reg1_gap": ("vit_base_patch16_rope_reg1_gap_256.sbb_in1k", "rope"),
    "DINOv3": ("vit_base_patch16_dinov3.lvd1689m", "rope"),
    "rope_ape": ("vit_base_patch16_rope_ape_224.naver_in1k", "hybrid"),
    "supervised": ("google/vit-base-patch16-224", "ape"),
    "augreg": ("vit_base_patch16_224.augreg_in1k", "ape"),
    "sam": ("vit_base_patch16_224.sam_in1k", "ape"),
    "deit3": ("deit3_base_patch16_224.fb_in1k", "ape"),
    "dino": ("vit_base_patch16_224.dino", "ape"),
}


@dataclass
class Backbone:
    """A frozen model plus what the suite needs to know about it."""

    name: str
    model: nn.Module
    source: str  # "timm" or "transformers"
    family: str  # "rope", "ape" or "hybrid"
    mean: tuple
    std: tuple
    processor: object = None  # the model's own ImageNet preprocessing

    def __post_init__(self):
        self.model.eval().requires_grad_(False)
        if next(self.model.parameters()).dtype != torch.float32:
            raise ValueError("use a float32 model")

    @property
    def device(self):
        return next(self.model.parameters()).device

    @property
    def blocks(self):
        return get_vit_blocks(self.model, self.source)

    @property
    def n_prefix(self):
        return 1 if self.source == "transformers" else self.model.num_prefix_tokens

    @property
    def tap(self):
        """Norm before the last block's attention: where our probes and block 11 SSDC read."""
        last = self.blocks[-1]
        return last.norm1 if self.source == "timm" else last.layernorm_before

    def normalise(self, images):
        """uint8 [B, H, W, 3] to a normalised float batch on the model's device."""
        x = torch.as_tensor(images).to(self.device).permute(0, 3, 1, 2).float() / 255
        mean, std = (torch.tensor(v, device=x.device)[None, :, None, None] for v in (self.mean, self.std))
        return (x - mean) / std

    def features(self, x):
        """Tokens at the tap, from the model's own forward pass, so any hook or patch applies."""
        seen = []
        handle = self.tap.register_forward_hook(lambda module, args, out: seen.append(out))
        try:
            if self.source == "timm":
                self.model(x)  # loaded with dynamic_img_size, so any multiple of 16 px works
            else:
                self.model(pixel_values=x, interpolate_pos_encoding=x.shape[-1] != 224)
        finally:
            handle.remove()
        if len(seen) != 1:
            raise RuntimeError(f"the tap ran {len(seen)} times in one forward pass")
        return seen[0]


def load_backbone(name, device=None, size=224):
    """Load one of MODELS in float32. size only sets the model's own ImageNet preprocessing."""
    checkpoint, family = MODELS[name]
    if name == "supervised":
        model, processor, source = load_ape(checkpoint, device)
        processor.size = {"height": size, "width": size}
        mean, std = processor.image_mean, processor.image_std
    else:
        import timm

        loader = load_ape_timm if family == "ape" else load_rope
        model, processor, source = loader(checkpoint, device, input_size=size)
        config = timm.data.resolve_model_data_config(model)
        mean, std = config["mean"], config["std"]
    return Backbone(name, model, source, family, tuple(mean), tuple(std), processor)


def _drop_rope(module, args, kwargs):
    if kwargs.get("rope") is None:
        raise RuntimeError("this block received no rotary embedding to remove")
    return args, {**kwargs, "rope": None}


@contextmanager
def rope_off(backbone, blocks=None):
    """No rotations in the given blocks (all of them by default)."""
    chosen = range(len(backbone.blocks)) if blocks is None else blocks
    handles = [
        backbone.blocks[i].register_forward_pre_hook(_drop_rope, with_kwargs=True) for i in chosen
    ]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def rope_rescaled(backbone, size, rows=True, columns=True):
    """Swap how rotations scale with the input, along the rows, the columns or both.

    The naver models count positions in patches. Here a larger grid is squeezed into the range they
    have at 224 px, so one patch at 448 px is half a step. reg1_gap already does that, and here it
    counts in the patch steps it has at 224 px instead. At 224 px nothing changes.
    """
    rope = getattr(backbone.model, "rope", None)
    if getattr(rope, "bands", None) is None or not hasattr(rope, "ref_feat_shape") or rope.in_pixels:
        raise ValueError(f"{backbone.name} has no rotary table that can be rescaled")
    here, there = size // PATCH, SIZE // PATCH
    saved = rope.ref_feat_shape
    own = (here, here) if saved is None else tuple(saved)
    other = (there, there) if saved is None else tuple(n * here / there for n in own)
    rope.ref_feat_shape = tuple(b if swap else a for a, b, swap in zip(own, other, (rows, columns)))
    try:
        yield
    finally:
        rope.ref_feat_shape = saved


@contextmanager
def heads_off(backbone, heads, window=range(6)):
    """No rotations in the window and, after it, in single heads: {block: [head, ...]} (RB-0 and RB-7a arms)."""

    def hook_for(chosen):
        def hook(module, args, kwargs):
            table = kwargs["rope"]  # [patches, sines then cosines], shared by the heads
            if table.dim() != 2:
                raise RuntimeError("expected one rotary table for all heads")
            sin, cos = table.chunk(2, -1)
            still = torch.cat([torch.zeros_like(sin), torch.ones_like(cos)], -1)
            pick = torch.zeros(module.num_heads, 1, 1, dtype=torch.bool, device=table.device)
            pick[list(chosen)] = True
            return args, {**kwargs, "rope": torch.where(pick, still, table)}

        return hook

    with rope_off(backbone, window):
        handles = [
            backbone.blocks[block].attn.register_forward_pre_hook(hook_for(chosen), with_kwargs=True)
            for block, chosen in heads.items()
        ]
        try:
            yield
        finally:
            for handle in handles:
                handle.remove()


@contextmanager
def ape_off(backbone):
    """The whole learned position embedding set to zero, as in the RB runs."""
    model = backbone.model
    embedding = (
        model.vit.embeddings.position_embeddings if backbone.source == "transformers" else model.pos_embed
    )
    saved = embedding.detach().clone()
    try:
        with torch.no_grad():
            embedding.zero_()
        yield
    finally:
        with torch.no_grad():
            embedding.copy_(saved)


@contextmanager
def position_off(backbone):
    """Remove every positional input: rotations, embedding, or both on the hybrid."""
    if backbone.family == "ape":
        with ape_off(backbone):
            yield
    elif backbone.family == "rope":
        with rope_off(backbone):
            yield
    else:
        with rope_off(backbone), ape_off(backbone):
            yield


# Conditions the suite knows by name. Anything else is passed in as a context manager.
CONDITIONS = {
    "off": position_off,
    "rope_off": rope_off,
    "ape_off": ape_off,
    "from_6": lambda backbone: rope_off(backbone, range(6)),
}
BASELINES = {
    "rope": ("intact", "off", "from_6"),
    "ape": ("intact", "off"),
    "hybrid": ("intact", "off", "rope_off", "ape_off"),
}
