"""Dense suite on tiny random models and synthetic pets. No downloads, CPU only."""

import hashlib
import io
import os
import sys
import tarfile
from contextlib import contextmanager

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "project_code", "src"))

from dense_prediction import backbones, compare, do_dense_prediction, fit_heads, pets, suite, tables  # noqa: E402

ALL_FAMILIES = ("rope", "hybrid", "ape", "transformers")


def tiny(family):
    torch.manual_seed(3)
    half = (0.5, 0.5, 0.5)
    if family == "transformers":
        from transformers import ViTConfig, ViTForImageClassification

        config = ViTConfig(hidden_size=32, num_hidden_layers=12, num_attention_heads=2, intermediate_size=64)
        model = ViTForImageClassification(config)
        torch.nn.init.normal_(model.vit.embeddings.position_embeddings)
        return backbones.Backbone("tiny", model, "transformers", "ape", half, half)
    shape = dict(img_size=224, patch_size=16, embed_dim=32, depth=12, num_heads=2, num_classes=10)
    if family == "ape":
        from timm.models.vision_transformer import VisionTransformer

        model = VisionTransformer(**shape, dynamic_img_size=True)
    else:
        from timm.models.eva import Eva

        model = Eva(**shape, use_rot_pos_emb=True, use_abs_pos_emb=family == "hybrid", dynamic_img_size=True)
    if model.pos_embed is not None:
        torch.nn.init.normal_(model.pos_embed)
    return backbones.Backbone("tiny", model, "timm", family, half, half)


@pytest.fixture(scope="module")
def data():
    """Bright rectangles on noise. The trimap has a border ring, and one image has no pet."""
    rng = np.random.default_rng(0)
    n = 40
    images = rng.integers(0, 90, (n, 224, 224, 3), dtype=np.uint8)
    masks = np.full((n, 224, 224), pets.BACKGROUND, np.uint8)
    for i in range(n):
        height, width = rng.integers(60, 120, 2)
        top, left = rng.integers(0, 224 - height), rng.integers(0, 224 - width)
        images[i, top : top + height, left : left + width] = rng.integers(150, 255, 3)
        masks[i, top : top + height, left : left + width] = pets.BORDER
        masks[i, top + 4 : top + height - 4, left + 4 : left + width - 4] = pets.FOREGROUND
    masks[-1] = pets.BACKGROUND
    thumbs = np.stack([np.asarray(Image.fromarray(x).resize((128, 128))) for x in images])
    found = [pets.box_centre(m) for m in masks]
    return pets.Pets(
        images=images,
        masks=masks,
        thumbs=thumbs,
        centres=np.array([c or (np.nan, np.nan) for c in found]),
        valid=np.array([c is not None for c in found]),
        parts={"train": np.arange(20), "dev": np.arange(20, 26), "test": np.arange(26, 40)},
    )


def resized(data, size):
    """The same pets at another input size. Targets stay as they are at 224."""
    def scale(arrays, side, how):
        return np.stack([np.asarray(Image.fromarray(a).resize((side, side), how)) for a in arrays])

    return pets.Pets(
        images=scale(data.images, size, Image.Resampling.BICUBIC),
        masks=scale(data.masks, size, Image.Resampling.NEAREST),
        thumbs=scale(data.images, pets.LAYOUTS[size].object * 16, Image.Resampling.BICUBIC),
        centres=data.centres, valid=data.valid, parts=data.parts,
    )


@pytest.fixture(scope="module")
def larger(data):
    return {size: resized(data, size) for size in (320, 448)}


@pytest.fixture(scope="module")
def fitted(data):
    return {f: (b := tiny(f), fit_heads(b, data, batch_size=8)) for f in ALL_FAMILIES}


@pytest.mark.parametrize("size", [224, 320, 448])
@pytest.mark.parametrize("family", ALL_FAMILIES)
def test_no_position_means_no_movement(fitted, data, larger, family, size):
    backbone, heads = fitted[family]
    data = larger.get(size, data)
    rows = data.rows("test", valid_only=True)
    offsets = np.repeat(data.layout.test_placements()[None], len(rows), 0)
    gaps = {}
    for condition in ("intact", "off"):
        with torch.no_grad(), suite.applied(backbone, condition):
            pooled, _ = suite._placed(backbone, data, rows, offsets)
        gaps[condition] = float((pooled - pooled[:, :1]).abs().max())
    assert gaps["off"] < 1e-5 < 1e-3 < gaps["intact"]
    # A head can amplify that rounding, more so on random weights, but both sides still tie.
    for used in (heads, fit_heads(backbone, data, "off", batch_size=8)):
        off = suite.predict(backbone, data, used, ("placement",), "off", batch_size=8)["placement"]
        values = suite.per_image("placement", off, used)
        assert all((v == 50).all() for k, v in values.items() if k.startswith("side"))
        assert max(np.abs(v).max() for k, v in values.items() if k.startswith("tracking")) < 5


@pytest.mark.parametrize("family", ALL_FAMILIES)
def test_conditions_leave_the_model_and_the_heads_alone(fitted, data, family):
    backbone, heads = fitted[family]
    digest = heads.digest()
    first = suite.predict(backbone, data, heads, batch_size=8)
    for condition in backbones.BASELINES[backbone.family][1:]:
        changed = suite.predict(backbone, data, heads, intervention=condition, batch_size=8)
        assert not np.array_equal(changed["placement"]["prediction"], first["placement"]["prediction"])
    again = suite.predict(backbone, data, heads, batch_size=8)
    for task in suite.TASKS:
        for key in first[task]:
            assert np.array_equal(first[task][key], again[task][key]), (task, key)
    assert heads.digest() == digest


def test_leaky_interventions_are_caught(data, fitted):
    from contextlib import nullcontext

    backbone, heads = tiny("rope"), fitted["rope"][1]

    def forgotten_hook(model):
        model.blocks[0].register_forward_hook(lambda *a: None)
        return nullcontext()

    def changed_weight(model):
        model.blocks[3].mlp.fc1.weight.data.add_(1)
        return nullcontext()

    # The check compares the model before and after the context, so the change must happen inside it.
    def inside(change):
        from contextlib import contextmanager

        @contextmanager
        def context(model):
            change(model)
            yield

        return context

    for change in (forgotten_hook, changed_weight):
        with pytest.raises(RuntimeError, match="left a hook"):
            do_dense_prediction(backbone, "placement", inside(change), data, heads, limit=2)


def test_a_custom_context_manager_gets_the_raw_model(fitted, data):
    backbone, heads = fitted["rope"]
    from contextlib import contextmanager

    @contextmanager
    def silence_block_9(model):
        assert model is backbone.model
        handle = model.blocks[9].register_forward_hook(lambda m, a, out: a[0])
        yield
        handle.remove()

    edited = do_dense_prediction(backbone, "segmentation", silence_block_9, data, heads)
    intact = do_dense_prediction(backbone, "segmentation", None, data, heads)
    assert edited["heads"] == intact["heads"] == heads.digest()
    assert not np.array_equal(edited["output"]["confusion"], intact["output"]["confusion"])
    same = compare("segmentation", intact["output"], intact["output"], heads)
    assert same["miou"] == (0.0, 0.0)


def test_named_conditions_equal_the_p4_ones(data):
    """intact / off / from_6 against p4_offsets' baseline / floor / window on the real ViT-S layout."""
    import timm
    from experiments.rope.p4_offsets.attention import intervention

    torch.manual_seed(0)
    model = timm.create_model("vit_small_patch16_rope_224.naver_in1k", pretrained=False, dynamic_img_size=True)
    backbone = backbones.Backbone("small", model, "timm", "rope", (0.5,) * 3, (0.5,) * 3)
    x = backbone.normalise(data.images[:2])
    with torch.no_grad():
        for ours, theirs in (("intact", "baseline"), ("off", "floor"), ("from_6", "window")):
            with suite.applied(backbone, ours):
                a = backbone.features(x)
            with suite.applied(backbone, lambda m, arm=theirs: intervention(m, "small", arm)):
                assert torch.equal(a, backbone.features(x)), ours


def test_which_rotations_count_in_patches():
    """On a 28 grid, naver turns by the same angle per patch, reg1-gap and DINOv3 per share of the image."""
    import timm

    def turns(rope, side, k):
        table = rope.get_embed(shape=(side, side))
        sin, cos = table.chunk(2, -1) if torch.is_tensor(table) else table
        sin, cos = (v.reshape(side, side, -1) for v in (sin, cos))
        return torch.cat([cos[0, 0] * cos[at] + sin[0, 0] * sin[at] for at in ((0, k), (k, 0))])

    for name, (checkpoint, family) in backbones.MODELS.items():
        if family == "ape":
            continue
        rope = timm.create_model(checkpoint, pretrained=False, depth=1, dynamic_img_size=True).eval().rope
        per_patch = torch.allclose(turns(rope, 14, 1), turns(rope, 28, 1), atol=1e-4)
        per_share = torch.allclose(turns(rope, 14, 1), turns(rope, 28, 2), atol=1e-4)
        assert per_patch == (name in ("naver", "small", "rope_ape")), name
        assert per_share == (name in ("reg1_gap", "DINOv3")), name


def real_rope(name):
    """The model's own rotary settings on random weights."""
    import timm

    model = timm.create_model(backbones.MODELS[name][0], pretrained=False, depth=2, dynamic_img_size=True)
    for key, weight in model.named_parameters():
        if "attn" in key and weight.dim() == 2:
            torch.nn.init.normal_(weight, std=0.1)  # timm's start is so small that attention is uniform
    return backbones.Backbone(name, model, "timm", "rope", (0.5,) * 3, (0.5,) * 3)


@pytest.mark.parametrize("name", ["naver", "small", "reg1_gap"])
def test_rescaling_swaps_patch_steps_and_image_steps(name):
    from dense_prediction import run_scaling

    backbone = real_rope(name)
    rope = backbone.model.rope
    table = lambda side: rope.get_embed((side, side)).reshape(side, side, -1)  # noqa: E731
    small, native = table(14), table(28)
    assert max(run_scaling.table_gaps(backbone).values()) < 1e-5
    grid = torch.arange(28).float() / (2 if name != "reg1_gap" else 1) * (1 if name != "reg1_gap" else 16 / 14)
    with backbones.rope_rescaled(backbone, 448):
        both = table(28)
    # The slowest-turning column channel gives the coordinate back: angle = coordinate * band.
    sin = [t[0, 1:, :].reshape(27, -1) for t in (both,)][0]
    angles = grid[1:, None] * rope.bands
    assert all((sin - angles[:, [k]].sin()).abs().amax(0).min() < 1e-5 for k in range(len(rope.bands)))
    with backbones.rope_rescaled(backbone, 224):
        assert torch.allclose(table(14), small, atol=1e-6)
    assert torch.equal(table(28), native)
    x = torch.randn(1, 3, 448, 448)
    with torch.no_grad():
        plain = backbone.features(x)
        with backbones.rope_rescaled(backbone, 448):
            assert (backbone.features(x) - plain).abs().max() > 1e-3
        assert torch.equal(backbone.features(x), plain)


def test_only_known_rotary_tables_are_rescaled(fitted):
    import timm

    dinov3 = timm.create_model(backbones.MODELS["DINOv3"][0], pretrained=False, depth=1, dynamic_img_size=True)
    for backbone in (fitted["ape"][0], backbones.Backbone("DINOv3", dinov3, "timm", "rope", (0,) * 3, (1,) * 3)):
        with pytest.raises(ValueError, match="no rotary table"), backbones.rope_rescaled(backbone, 448):
            pass


def test_single_heads_lose_their_rotations(fitted, data):
    backbone, _ = fitted["rope"]
    x = backbone.normalise(data.images[:2])

    def tokens(heads, window=range(6)):
        with torch.no_grad(), suite.applied(backbone, lambda model: backbones.heads_off(backbone, heads, window)):
            return backbone.features(x)

    with torch.no_grad(), suite.applied(backbone, "from_6"):
        recovery = backbone.features(x)
    assert torch.equal(tokens({}), recovery)
    one = tokens({7: [0]})
    assert not torch.allclose(one, recovery, atol=1e-5) and not torch.allclose(one, tokens({7: [1]}), atol=1e-5)
    with torch.no_grad(), backbones.rope_off(backbone, [0, 1, 2, 3, 4, 5, 7]):
        whole_block = backbone.features(x)
    assert torch.allclose(tokens({7: [0, 1]}), whole_block, atol=1e-5)


def test_box_centre_uses_the_tight_foreground_box():
    mask = np.full((224, 224), pets.BORDER, np.uint8)
    mask[10:30, 100:180] = pets.FOREGROUND
    mask[29, 199] = pets.FOREGROUND
    assert pets.box_centre(mask) == [20 / 224, 150 / 224]
    assert pets.box_centre(np.full((224, 224), pets.BORDER)) is None


@pytest.mark.parametrize("size", [224, 320, 448])
def test_placements_move_the_same_patches(fitted, data, larger, size):
    backbone, _ = fitted["rope"]
    data = larger.get(size, data)
    layout, seen = data.layout, []
    handle = backbone.model.register_forward_pre_hook(lambda m, a: seen.append(a[0].clone()))
    offsets = np.repeat(layout.test_placements()[None], 2, 0)
    _, target = suite._placed(backbone, data, data.rows("test", 2), offsets)
    handle.remove()
    patches = F.unfold(seen[0], 16, stride=16).transpose(1, 2)  # [8, side * side, 768]
    keys = [sorted(hashlib.md5(p.numpy().tobytes()).hexdigest() for p in image) for image in patches]
    assert keys[0] == keys[1] == keys[2] == keys[3] != keys[4]
    assert np.allclose(target[:, 1] - target[:, 0], [layout.shift / layout.side, 0])
    assert np.allclose(target[:, 3] - target[:, 2], [0, layout.shift / layout.side])
    # The four placements sit symmetrically around the middle of the canvas.
    middles = layout.test_placements() + layout.object / 2 - layout.side / 2
    assert np.array_equal(middles[[0, 2]], -middles[[1, 3]])
    train = suite.training_placements(300, layout)
    assert train.min() == 0 and train.max() == layout.side - layout.object
    assert all(len({tuple(p) for p in four}) == 4 for four in train)
    assert np.array_equal(train[:50], suite.training_placements(50, layout))


def test_the_224_protocol_is_pinned():
    """The first run used these placements. Changing them would make its frozen heads wrong."""
    layout = pets.LAYOUTS[224]
    assert layout.test_placements().tolist() == [[1, 3], [5, 3], [3, 1], [3, 5]]
    draws = suite.training_placements(5397, layout).astype(np.int64)
    assert hashlib.sha256(draws.tobytes()).hexdigest()[:16] == "24acdee21471625a"
    assert np.array_equal(pets.LAYOUTS[448].test_placements(), 2 * layout.test_placements())


@pytest.mark.parametrize("family", ALL_FAMILIES)
def test_several_heads_share_one_pass(fitted, larger, family):
    backbone, heads = fitted[family]
    data = larger[448]
    own = fit_heads(backbone, data, batch_size=8)
    for condition in ("intact", "off"):
        together = suite.predict(backbone, data, [own, heads], intervention=condition, batch_size=8)
        for used, output in zip((own, heads), together):
            alone = suite.predict(backbone, data, used, intervention=condition, batch_size=8)
            assert all(np.array_equal(output[t][k], alone[t][k]) for t in alone for k in alone[t])


def test_box_centre_gain_is_over_the_training_median(fitted, data):
    backbone, heads = fitted["rope"]
    output = suite.predict(backbone, data, heads, ("box_centre",), batch_size=8)["box_centre"]
    boxes = data.centres[data.rows("train", valid_only=True)]
    guess = np.median(boxes, 0)
    assert np.array_equal(output["guess"], guess)
    assert (np.abs(boxes - guess).mean(0) <= np.abs(boxes - boxes.mean(0)).mean(0) + 1e-12).all()
    always = {**output, "prediction": np.broadcast_to(guess, output["prediction"].shape)}
    values = suite.summarise("box_centre", always, heads)
    assert all(value == 0 for key, (value, _) in values.items() if key.startswith("gain"))


def test_metrics_on_known_answers(fitted):
    heads = fitted["rope"][1]
    target = np.tile((pets.LAYOUTS[224].test_placements() + 4) / 14, (5, 1, 1))
    output = {"rows": np.arange(5), "target": target, "shift": np.array(4 / 14)}
    perfect = np.repeat(target[:, :, None], 2, 2)
    values = suite.summarise("placement", {**output, "prediction": perfect}, heads)
    for key, (value, _) in values.items():
        expected = {"error": 0, "leak": 0, "tracking": 100, "direction": 100, "side": 100}[key.split("_")[0]]
        assert abs(value - expected) < 1e-9, key
    constant = {**output, "prediction": np.full_like(perfect, 0.5)}
    values = suite.summarise("placement", constant, heads)
    assert values["tracking_pooled_y"][0] == 0
    assert values["direction_pooled_y"][0] == values["side_prefix_x"][0] == 50


def test_confusion_and_miou_by_brute_force():
    torch.manual_seed(1)
    patches, w, b = torch.randn(3, 196, 8), torch.randn(8), torch.tensor(0.1)
    masks = torch.randint(1, 4, (3, 224, 224))
    counts = suite.confusion(patches, w, b, masks)
    guess = F.interpolate((patches @ w + b).view(3, 1, 14, 14), size=224, mode="bilinear")[:, 0] > 0
    for i in range(3):
        for column, (truth, called) in enumerate(((2, False), (2, True), (1, False), (1, True))):
            assert counts[i, column] == ((masks[i] == truth) & (guess[i] == called)).sum()
    tn, fp, fn, tp = counts.sum(0).tolist()
    assert abs(suite.miou(counts.numpy().sum(0)) - 50 * (tp / (tp + fp + fn) + tn / (tn + fp + fn))) < 1e-9


def test_segmentation_fit_is_the_weighted_ridge_solution():
    torch.manual_seed(2)
    patches = torch.randn(6, 196, 5) * torch.tensor([1.0, 3.0, 0.2, 1.0, 10.0]) + 2
    masks = torch.randint(1, 4, (6, 224, 224))
    fit = suite._SegmentationFit()
    for part in (slice(0, 4), slice(4, 6)):
        fit.add(patches[part], masks[part])
    w, b = fit.solve()
    # Minimise  mean(weight * (x w + b - y)^2) + 0.01 * |scale * w|^2  with y = target / weight.
    x = patches.flatten(0, 1).double().numpy()
    area = [F.avg_pool2d((masks == k).float(), 16).flatten().double().numpy() for k in (1, 2)]
    weight, y = area[0] + area[1], (area[0] - area[1]) / (area[0] + area[1])
    share = weight / weight.sum()
    mean = share @ x
    scale = np.sqrt(share @ (x - mean) ** 2)
    rows = np.vstack([np.sqrt(share)[:, None] * np.c_[x, np.ones(len(x))], 0.1 * np.c_[np.diag(scale), np.zeros(5)]])
    solution = np.linalg.lstsq(rows, np.r_[np.sqrt(share) * y, np.zeros(5)], rcond=None)[0]
    assert np.allclose(np.r_[w, b], solution, atol=1e-6)


def test_paired_errors(fitted):
    heads = fitted["rope"][1]
    rng = np.random.default_rng(0)
    counts = rng.integers(100, 5000, (400, 4))
    better = counts + [0, -90, 0, 90]
    difference, error = compare(
        "segmentation", {"rows": np.arange(400), "confusion": better}, {"rows": np.arange(400), "confusion": counts}, heads
    )["miou"]
    alone = suite.summarise("segmentation", {"confusion": counts}, heads)["miou"][1]
    assert difference > 0 and 0 < error < alone / 5  # sharing the images removes most of the noise
    with pytest.raises(ValueError, match="different images"):
        compare("segmentation", {"rows": np.arange(3)}, {"rows": np.arange(1, 4)}, heads)


def test_prepare_from_archives(tmp_path, monkeypatch):
    """The real download path on a small archive served from disk."""
    rng = np.random.default_rng(4)
    names = {"trainval": [f"Cat_{i}" for i in range(7)], "test": [f"dog_{i}" for i in range(5)]}
    remote = tmp_path / "remote"
    remote.mkdir()

    def add(tar, name, raw):
        info = tarfile.TarInfo(name)
        info.size = len(raw)
        tar.addfile(info, io.BytesIO(raw))

    def picture(array, kind):
        stream = io.BytesIO()
        Image.fromarray(array).save(stream, kind)
        return stream.getvalue()

    with tarfile.open(remote / "annotations.tar.gz", "w:gz") as notes, tarfile.open(
        remote / "images.tar.gz", "w:gz"
    ) as images:
        for split, members in names.items():
            add(notes, f"annotations/{split}.txt", "".join(f"{m} 1 1 1\n" for m in members).encode())
            for m in members:
                height, width = rng.integers(100, 300, 2)
                trimap = np.full((height, width), 2, np.uint8)
                trimap[height // 4 : height // 2, width // 2 :] = 1
                add(notes, f"annotations/trimaps/{m}.png", picture(trimap, "PNG"))
                add(notes, f"annotations/trimaps/._{m}.png", b"junk")
                add(images, f"images/{m}.jpg", picture(rng.integers(0, 255, (height, width, 3), np.uint8), "JPEG"))
        add(images, "images/unused.mat", b"junk")
    monkeypatch.setattr(pets, "HOSTS", ("file:///nowhere/", f"file://{remote}/"))
    monkeypatch.setattr(pets, "ARCHIVES", {
        p.name: hashlib.md5(p.read_bytes()).hexdigest() for p in remote.iterdir()
    })
    monkeypatch.setattr(pets, "N_TRAIN", 5)
    monkeypatch.setattr(pets, "N_DEV", 2)
    monkeypatch.setattr(pets.time, "sleep", lambda s: None)
    data = pets.load(tmp_path / "pets")
    assert {k: len(v) for k, v in data.parts.items()} == {"train": 5, "dev": 2, "test": 5}
    assert data.images.shape == (12, 224, 224, 3) and data.thumbs.shape == (12, 128, 128, 3)
    assert data.valid.all() and np.allclose(data.centres, [0.375, 0.75], atol=0.01)
    order = np.random.default_rng(pets.SPLIT_SEED)
    trainval, test = (order.permutation(sorted(names[k])).tolist() for k in ("trainval", "test"))
    assert pets.split_ids(names["trainval"], names["test"]) == {
        "train": trainval[:5], "dev": trainval[5:7], "test": test,
    }
    assert np.array_equal(pets.load(tmp_path / "pets").masks, data.masks)
    large = pets.load(tmp_path / "pets", size=448)
    assert large.images.shape == (12, 448, 448, 3) and large.thumbs.shape == (12, 256, 256, 3)
    assert np.array_equal(large.centres, data.centres) and np.array_equal(large.valid, data.valid)
    assert {k: v.tolist() for k, v in large.parts.items()} == {k: v.tolist() for k, v in data.parts.items()}
    assert (large.masks[:, 1::2, 1::2] == data.masks).mean() > 0.95


def test_baseline_runner_writes_a_complete_record(data, tmp_path, monkeypatch, capsys):
    import json

    from dense_prediction import run_baselines

    monkeypatch.setattr(run_baselines, "load_backbone", lambda name: tiny("hybrid"))
    record = run_baselines.run("rope_ape", data, tmp_path, batch_size=8)
    run_baselines.show(record)
    assert "PASS backbone unchanged" in capsys.readouterr().out
    saved = json.loads((tmp_path / "rope_ape.json").read_text())
    assert set(saved["results"]) == {"intact", "off", "rope_off", "ape_off", "off_refit"}
    assert set(saved["cost"]) == {"off", "rope_off", "ape_off"}
    assert suite.Heads.load(tmp_path / "heads" / "rope_ape.npz").digest() == saved["heads"]
    with np.load(tmp_path / "outputs" / "rope_ape.npz") as arrays:
        assert arrays["intact/segmentation/confusion"].shape == (14, 4)
        assert arrays["off/placement/prediction"].shape == (13, 4, 2, 2)


def printed_tables(folder, monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["tables", str(folder)])
    capsys.readouterr()
    tables.main()
    return capsys.readouterr().out


def test_refit_under_one_condition(fitted, data, tmp_path, monkeypatch, capsys):
    import json

    from dense_prediction import run_baselines

    backbone, _ = fitted["rope"]
    monkeypatch.setattr(run_baselines, "load_backbone", lambda name: backbone)
    monkeypatch.setattr(pets, "load", lambda root, size: data)
    arguments = ["run_baselines", "--models", "naver", "--out", str(tmp_path), "--refit", "from_6", "--batch-size", "8"]
    monkeypatch.setattr("sys.argv", arguments)
    run_baselines.main()
    assert "from_6_refit" in capsys.readouterr().out
    saved = json.loads((tmp_path / "naver_refit_from_6.json").read_text())
    heads = fit_heads(backbone, data, "from_6", batch_size=8)
    assert saved["heads"] == heads.digest()
    direct = do_dense_prediction(backbone, "placement", "from_6", data, heads, batch_size=8)["metrics"]
    found = saved["results"]["from_6_refit"]["placement"]
    assert found["tracking_pooled_y"] == pytest.approx(direct["tracking_pooled_y"])
    assert tables.pm(found["tracking_pooled_y"]) in printed_tables(tmp_path, monkeypatch, capsys)


def test_runner_at_448_scores_its_own_and_the_224_heads(fitted, larger, tmp_path, monkeypatch, capsys):
    import json

    from dense_prediction import run_baselines

    backbone, heads = fitted["rope"]
    monkeypatch.setattr(run_baselines, "load_backbone", lambda name: backbone)
    record = run_baselines.run("naver", larger[448], tmp_path, batch_size=8, carried=heads)
    run_baselines.show(record)
    assert "intact, 224 heads" in capsys.readouterr().out
    saved = json.loads((tmp_path / "naver_448.json").read_text())
    assert saved["size"] == 448 and set(saved["results"]) == {"intact", "off", "from_6"}
    assert saved["heads_224"]["digest"] == heads.digest() != saved["heads"]
    direct = do_dense_prediction(backbone, "placement", "off", larger[448], heads, batch_size=8)
    assert saved["heads_224"]["results"]["off"]["placement"]["tracking_pooled_y"] == [
        pytest.approx(v) for v in direct["metrics"]["tracking_pooled_y"]
    ]
    assert not any(gate.startswith("P4") for gate in saved["gates"])
    with np.load(tmp_path / "outputs" / "naver_448.npz") as arrays:
        assert arrays["heads_224/off/placement/prediction"].shape == (13, 4, 2, 2)
    out = printed_tables(tmp_path, monkeypatch, capsys)
    assert "### 224 heads against own heads, after recovery (448 px)" in out and "failed: none" in out
    for kind in (saved, saved["heads_224"]):
        assert tables.pm(kind["results"]["from_6"]["placement"]["tracking_pooled_x"]) in out


def test_scaling_runner(fitted, data, larger, tmp_path, monkeypatch, capsys):
    import json

    from dense_prediction import run_scaling

    backbone, heads = fitted["rope"]
    monkeypatch.setattr(run_scaling, "load_backbone", lambda name, size=224: backbone)
    frozen = {"224": heads, "448": fit_heads(backbone, larger[448], batch_size=8)}
    record = run_scaling.run("naver", data, larger[448], tmp_path, frozen, batch_size=8, limit=8)
    run_scaling.show(record)
    assert "FAIL" not in capsys.readouterr().out
    saved = json.loads((tmp_path / "naver_scaling_448.json").read_text())
    assert set(saved["results"]) == {"224", "448", "rescaled"}
    assert set(saved["results"]["224"]) == {"native", "both", "rows", "columns", "from_6_both"}

    @contextmanager
    def by_hand(model):
        """The reference grid raxec's PR 16 sets for the same edit."""
        model.rope.ref_feat_shape = (14, 14)
        yield
        model.rope.ref_feat_shape = None

    new = fit_heads(backbone, larger[448], by_hand, batch_size=8)
    assert new.digest() == saved["heads"]["rescaled"]
    for head, used in (("224", frozen["224"]), ("rescaled", new)):
        direct = do_dense_prediction(backbone, "placement", by_hand, larger[448], used, limit=8, batch_size=8)
        for key, pair in direct["metrics"].items():
            assert saved["results"][head]["both"]["placement"][key] == pytest.approx(pair)
    before = saved["tracking_224"]["tracking_pooled_x"][0]
    row = saved["reading"]["pooled"]["rescaled_x"]
    assert row["margin"][0] == pytest.approx(row["tracking"] - 2 / 3 * before, abs=1e-6)
    assert row["passes"] == (row["margin"][0] >= 0)


@pytest.mark.parametrize("old, new, verdict", [
    ((70, 70), (0, 0), "scaling explains it"), ((70, 60), (70, 70), "scaling is not the whole reason"),
    ((60, 70), (70, 60), "open"),
])
def test_scaling_verdicts(old, new, verdict):
    """At 224 px the head follows the whole move, so the line is 66.7%."""
    from dense_prediction import run_scaling

    def moves(rows, columns):
        prediction = np.zeros((5, 4, 2, 2))
        prediction[:, 1, :, 0], prediction[:, 3, :, 1] = rows / 100, columns / 100
        return {"rows": np.arange(5), "prediction": prediction, "target": np.zeros((5, 4, 2)), "shift": np.array(1.0)}

    outputs = {head: {"both": {"placement": moves(*pair)}} for head, pair in (("224", old), ("rescaled", new))}
    used = dict.fromkeys(("224", "rescaled"))
    found = run_scaling.reading("naver", outputs, moves(100, 100), used)
    assert found["pooled"]["verdict"] == found["prefix"]["verdict"] == verdict
    assert run_scaling.reading("reg1_gap", outputs, moves(100, 100), used)["pooled"]["verdict"] == "read on its own"


def test_scaling_top1_on_the_same_images(tmp_path, monkeypatch, capsys):
    import timm
    from dense_prediction import run_scaling

    backbone = real_rope("small")
    backbone.processor = timm.data.create_transform((3, 448, 448))
    monkeypatch.setattr(run_scaling, "load_backbone", lambda name, size: backbone)
    noise = np.random.default_rng(2).integers(0, 255, (5, 256, 256, 3), np.uint8)
    x = torch.stack([backbone.processor(Image.fromarray(a)) for a in noise])
    with torch.no_grad():
        labels = backbone.model(x).argmax(-1).tolist()
    items = [{"image": Image.fromarray(a), "label": k} for a, k in zip(noise, labels)]
    record = run_scaling.top1("small", items, tmp_path, batch_size=2)
    run_scaling.show(record)
    assert record["top1"]["native"][0] == 100 and record["correct"]["native"] == "11111"
    assert "top-1" in capsys.readouterr().out


@pytest.mark.parametrize("name", ["naver", "small", "reg1_gap"])
def test_the_shipped_scaling_records_fit_together(name):
    import json

    folder = suite.HEADS.parent
    record = json.loads((folder / f"{name}_scaling_448.json").read_text())
    top1 = json.loads((folder / f"{name}_scaling_top1_448.json").read_text())
    assert suite.Heads.load(suite.HEADS / f"{name}_scaling_448.npz").digest() == record["heads"]["rescaled"]
    assert [record["heads"][str(size)] for size in (224, 448)] == [suite.load_heads(name, s).digest() for s in (224, 448)]
    assert all(passed for passed, _ in record["gates"].values())
    for readout, rows in record["reading"].items():
        for head in ("224", "rescaled"):
            for axis in "yx":
                row = rows[f"{head}_{axis}"]
                line = record["tracking_224"][f"tracking_{readout}_{axis}"][0] * 2 / 3
                assert row["line"] == pytest.approx(line) and row["passes"] == (row["tracking"] >= line)
    right = {arm: 100 * np.mean([int(c) for c in digits]) for arm, digits in top1["correct"].items()}
    assert right == {arm: pytest.approx(top1["top1"][arm][0]) for arm in right}


def test_the_results_page_shows_the_scaling_tables():
    found = tables.records(suite.HEADS.parent, "_scaling_448")
    page = (suite.HEADS.parent / "README.md").read_text()
    for text in (tables.scaling(found), tables.scaling(found, "prefix"), tables.scaling_margins(found),
                 tables.scaling_health(found, suite.HEADS.parent)):
        assert text in page


@pytest.mark.parametrize("name", backbones.MODELS)
def test_the_shipped_heads_are_the_recorded_ones(name):
    import json

    heads = suite.load_heads(name)
    record = json.loads((suite.HEADS.parent / f"{name}.json").read_text())
    assert heads.digest() == record["heads"] and all(passed for passed, _ in record["gates"].values())
    larger = json.loads((suite.HEADS.parent / f"{name}_448.json").read_text())
    assert suite.load_heads(name, 448).digest() == larger["heads"]
    assert larger["heads_224"]["digest"] == record["heads"]
    assert all(passed for passed, _ in larger["gates"].values())


def test_tables_show_the_saved_numbers(data, tmp_path, monkeypatch, capsys):
    import json

    from dense_prediction import run_baselines

    families = {"dino": "ape", "naver": "rope", "rope_ape": "hybrid"}
    monkeypatch.setattr(run_baselines, "load_backbone", lambda name: tiny(families[name]))
    saved = {name: run_baselines.run(name, data, tmp_path, batch_size=8) for name in families}
    seeds = {str(s): [0.1 * s] * 12 for s in (1, 3)}
    curves = {condition: {"batch": seeds, "image": seeds} for condition in ("intact", "off")}
    (tmp_path / "ssdc").mkdir()
    (tmp_path / "ssdc" / "dino.json").write_text(
        json.dumps({"model": "dino", "curves": curves, "gap_to_published": {"a": 2e-6}})
    )
    monkeypatch.setattr("sys.argv", ["tables", str(tmp_path), str(tmp_path / "ssdc")])
    tables.main()
    out = capsys.readouterr().out
    assert out.index("RoPE-B (naver)") < out.index("APE-B (DINO)")
    for name, record in saved.items():
        assert f"{record['results']['intact']['segmentation']['miou'][0]:.2f}" in out
        assert tables.pm(record["results"]["intact"]["placement"]["tracking_pooled_y"]) in out
    assert "0.200 (0.100 to 0.300)" in out and "largest gap 2.0e-06" in out
    blocks = [block.splitlines() for block in out.split("\n\n") if block.startswith("| ")]
    assert [len(block) for block in blocks] == [5, 5, 6, 5, 3]  # header, rule and one row per model or condition
    turns = saved["rope_ape"]["results"]["rope_off"]["placement"]
    assert blocks[2][4].startswith("| Rotations off | ") and tables.pm(turns["tracking_pooled_x"]) in blocks[2][4]
    assert all(len({line.count("|") for line in block}) == 1 for block in blocks)


@pytest.mark.parametrize("size", [224, 320])
@pytest.mark.parametrize("family", ["rope", "transformers"])
def test_ssdc_rules_use_the_published_shuffles(family, size):
    """The per-batch curve equals evaluate_ssdc's, and the per-image one uses per_image=True."""
    from experiments import ssdc_rpi_rules as rules
    from main.model import predict
    from main.prep_data import Data
    from metrics.ssdc import evaluate_ssdc
    from transformers import ViTImageProcessor

    assert predict is rules.predict
    backbone = tiny(family)
    rng = np.random.default_rng(1)
    noise = [rng.integers(0, 255, (256, 256, 3), np.uint8) for _ in range(10)]
    images = [{"image": Image.fromarray(array), "label": 0} for array in noise]
    if family == "transformers":
        processor = ViTImageProcessor(size={"height": size, "width": size})
    else:
        import timm

        processor = timm.data.create_transform((3, size, size), is_training=False)
    items = list(Data(images, processor, backbone.source, half=False))
    for rule in rules.RULES:
        torch.manual_seed(rules.SEEDS[0])
        expected, _ = evaluate_ssdc(backbone.model, processor, images, backbone.source, RPI=True, number_images=10,
                                    batch_size=4, half=False, num_workers=0, per_image=rule == "image",
                                    interpolate_pos_encoding=size != 224)
        assert np.allclose(rules.ssdc_curve(backbone, items, rule, rules.SEEDS[0], 4, size), expected, atol=1e-6)


def test_ssdc_anchors_are_found_for_every_model():
    from experiments.ssdc_rpi_rules import SEEDS, anchors

    assert len(anchors("naver")) == len(anchors("small")) == 24
    assert all(len(anchors(name)) == 2 for name in backbones.MODELS if name not in ("naver", "small"))
    assert abs(anchors("naver")["intact", "batch", SEEDS[0]] - 0.455148) < 1e-5
    assert abs(anchors("naver")["from_6", "image", SEEDS[0]] - 0.692687) < 1e-5
    assert {len(anchors(name, 320)) for name in ("naver", "small", "reg1_gap")} == {3}
    assert anchors("sam", 320) == {} and anchors("naver", 448) == {}


def test_head_scan_on_a_tiny_model(fitted, monkeypatch):
    from experiments import ssdc_rpi_rules as rules

    for name, heads in (("naver", 12), ("small", 6), ("reg1_gap", 12)):
        for size in (224, 320):
            known = rules.published_heads(name, size)
            assert {f"{b}_{h}" for b in range(6, 11) for h in range(heads)} <= set(known)
    import timm

    rng, backbone = np.random.default_rng(1), fitted["rope"][0]
    noise = [rng.integers(0, 255, (256, 256, 3), np.uint8) for _ in range(6)]
    images = [{"image": Image.fromarray(array), "label": 0} for array in noise]
    processor = timm.data.create_transform((3, 224, 224), is_training=False)
    monkeypatch.setattr(backbone, "processor", processor)
    monkeypatch.setattr(rules, "load_backbone", lambda name, size: backbone)
    record = rules.scan_heads("small", images, blocks=range(6, 8), check=1)
    assert set(record["ssdc"]) == {"from_6", "6_0", "6_1", "7_0", "7_1"} and len(set(record["ssdc"].values())) == 5
    assert set(record["gap_to_published"]) == {f"from_6/batch/{rules.SEEDS[0]}", f"6_0/batch/{rules.SEEDS[0]}"}
    rules.show(record)
    lowest = min((v, head) for head, v in record["ssdc"].items() if head != "from_6")
    first = f"{lowest[1].replace('_', '.')} ({record['ssdc']['from_6'] - lowest[0]:.3f})"
    assert f"| {record['ssdc']['from_6']:.3f} | {first}, " in tables.head_scan([record])
