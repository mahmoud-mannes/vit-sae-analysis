"""RPI's per_image option: the default rule is untouched and the new stream is fixed."""

import os
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "project_code", "src"))
sys.path.insert(0, HERE)

from fake_vit import FakeImageTimm, count_forward_hooks  # noqa: E402
from main.model import permute_patches, predict  # noqa: E402


def tokens(batch, side, channels=3):
    """Every value names its own image, channel and slot."""
    n = side * side
    ids = torch.arange(batch * channels * n, dtype=torch.float32)
    return ids.reshape(batch, channels, side, side)


def original_rule(output):
    """The hook body that predict() used before per_image existed."""
    B, C, H, W = output.shape
    out = output.view(B, C, -1).contiguous()
    perm = torch.randperm(out.shape[-1])
    return out[:, :, perm].view(B, C, H, W)


@pytest.mark.parametrize("side", [3, 14, 20, 28])
def test_default_is_bit_identical_to_the_original_rule(side):
    x = tokens(5, side)
    torch.manual_seed(20260908)
    expected, state = original_rule(x), torch.get_rng_state()
    torch.manual_seed(20260908)
    actual = permute_patches(x)
    assert torch.equal(actual, expected)
    assert torch.equal(torch.get_rng_state(), state)


@pytest.mark.parametrize("side", [3, 14, 20, 28])
def test_per_image_permutes_whole_patches_and_differs_between_images(side):
    x = tokens(4, side)
    out = permute_patches(x, per_image=True, generator=torch.Generator().manual_seed(0))
    n = side * side
    slots = (out.reshape(4, 3, n) - x.reshape(4, 3, n)[:, :, :1]).long()
    assert torch.equal(slots[:, 0], slots[:, 1]) and torch.equal(slots[:, 0], slots[:, 2])
    assert torch.equal(slots[:, 0].sort(1).values, torch.arange(n).expand(4, n))
    assert len({tuple(row.tolist()) for row in slots[:, 0]}) == 4


def test_per_image_stream_does_not_depend_on_batch_size():
    x = tokens(6, 14)
    draw = lambda parts: torch.cat(  # noqa: E731
        [permute_patches(p, per_image=True, generator=gen) for p in parts]
    )
    gen = torch.Generator().manual_seed(7)
    whole = draw([x])
    gen = torch.Generator().manual_seed(7)
    assert torch.equal(whole, draw([x[:1], x[1:4], x[4:]]))


@pytest.mark.parametrize("rule", ["image", "batch"])
def test_predict_matches_the_p4_shuffle_stream(rule):
    """Same seed, same images: predict() and p4_offsets/shuffle.py shuffle identically."""
    from experiments.rope.p4_offsets.shuffle import SEED, shuffle_patches
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(1)
    model = FakeImageTimm(grid_size=14).eval()
    data = TensorDataset(torch.randn(10, 3, 14, 14), torch.zeros(10, dtype=torch.long))
    seen = []
    handle = model.blocks[0].register_forward_pre_hook(lambda m, a: seen.append(a[0].clone()))
    torch.manual_seed(SEED)
    predict(model, DataLoader(data, batch_size=4), "timm", RPI=True, half=False,
            per_image=rule == "image")
    ours = torch.cat(seen)
    seen.clear()
    with torch.no_grad(), shuffle_patches(model, rule):
        for x, _ in DataLoader(data, batch_size=4):
            model(x)
    handle.remove()
    assert torch.equal(ours, torch.cat(seen))
    assert count_forward_hooks(model) == 0


def test_every_metric_forwards_per_image(monkeypatch):
    from metrics import effective_rank, robustness, ssdc

    calls = []

    def record(model, dataloader, *args, **kwargs):
        calls.append(kwargs.get("per_image"))
        for x, _ in dataloader:
            model(x)
        return 1.0

    model = FakeImageTimm(grid_size=3).eval()
    batches = [(torch.randn(2, 3, 3, 3), torch.zeros(2, dtype=torch.long))]
    for module in (ssdc, effective_rank, robustness):
        monkeypatch.setattr(module, "predict", record)
        monkeypatch.setattr(module, "prep_data", lambda *a, **k: batches)
    for flag in (False, True):
        ssdc.evaluate_ssdc(model, None, None, "timm", RPI=True, n_prefix=1, per_image=flag)
        effective_rank.evaluate_effective_rank(model, None, None, "timm", RPI=True, per_image=flag)
        robustness.evaluate_robustness(model, None, None, "timm", RPI=True, per_image=flag)
    assert calls == [False] * 4 + [True] * 4


def test_seeded_hook_used_by_the_feature_ablations():
    sys.path.insert(0, os.path.join(HERE, "..", "project_code", "src", "experiments"))
    from feature_ablation_ssdc import install_seeded_rpi_hook

    model = FakeImageTimm(grid_size=3).eval()
    x = torch.randn(4, 3, 3, 3)
    plain = model.patch_embed.proj(x)
    for per_image in (False, True):
        handle = install_seeded_rpi_hook(model, "timm", 5, per_image)
        out = model.patch_embed.proj(x)
        handle.remove()
        gen = torch.Generator().manual_seed(5)
        assert torch.equal(out, permute_patches(plain, per_image=per_image, generator=gen))
