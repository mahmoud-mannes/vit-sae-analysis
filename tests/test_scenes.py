"""ADE20K task on tiny random models and synthetic scenes. No downloads, CPU only."""

import hashlib
import io
import json
import os
import sys
import zipfile

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_dense_prediction import tiny  # noqa: E402

from dense_prediction import run_scenes, scenes, tables  # noqa: E402

COLOURS = {1: (230, 20, 20), 5: (20, 230, 20), 150: (20, 20, 230)}


def scene(rng, size, label_size):
    """Three classes in 8 x 8 blocks, one colour each, with some unlabelled blocks."""
    blocks = rng.choice([0, *COLOURS], (8, 8), p=[0.1, 0.3, 0.3, 0.3]).astype(np.uint8)
    paint = np.array([COLOURS.get(c, (128, 128, 128)) for c in blocks.ravel()], np.uint8).reshape(8, 8, 3)
    paint = np.clip(paint + rng.integers(-15, 15, paint.shape), 0, 255).astype(np.uint8)
    grow = lambda a, s: np.asarray(Image.fromarray(a).resize((s, s), Image.Resampling.NEAREST))  # noqa: E731
    return grow(paint, size), grow(blocks, label_size)


@pytest.fixture(scope="module", params=[224, 320, 448])
def data(request):
    rng, size = np.random.default_rng(0), request.param
    train, val = ([scene(rng, size, s) for _ in range(n)] for n, s in ((24, size), (6, 448)))
    images, labels = (
        {part: np.stack([pair[i] for pair in pairs]) for part, pairs in (("train", train), ("val", val))} for i in (0, 1)
    )
    return scenes.Scenes(images, labels)


def test_class_shares_by_brute_force():
    rng = np.random.default_rng(2)
    labels = rng.integers(0, 151, (2, 64, 64)).astype(np.uint8)
    found = scenes._areas(torch.as_tensor(labels), 4).numpy()
    for b, r, c in np.ndindex(2, 4, 4):
        cell = labels[b, 16 * r : 16 * r + 16, 16 * c : 16 * c + 16]
        assert np.array_equal(found[b, 4 * r + c], np.bincount(cell.ravel(), minlength=151))


def test_counts_and_iou_by_brute_force():
    rng = np.random.default_rng(3)
    scores = torch.as_tensor(rng.normal(size=(3, 150, 4, 4)), dtype=torch.float32)
    labels = torch.as_tensor(rng.integers(0, 151, (3, 56, 56)))
    counts = scenes._count(scores, labels).numpy()
    guess = F.interpolate(scores, size=56, mode="bilinear", align_corners=False).argmax(1).numpy() + 1
    truth = labels.numpy()
    for b in range(3):
        known = truth[b] > 0
        for c in (1, 7, 150):
            true, said = truth[b] == c, known & (guess[b] == c)
            assert counts[b, :, c - 1].tolist() == [(true & said).sum(), said.sum(), true.sum()]
    total = counts.sum(0)
    union = total[1] + total[2] - total[0]
    assert np.allclose(scenes.class_iou(total), 100 * total[0] / union)
    empty = np.zeros((3, 150), int)
    empty[:, 4] = 10
    assert scenes._scores(empty)["miou"] == 100  # classes that never occur are left out


@pytest.mark.parametrize("family", ["rope", "ape", "transformers"])
def test_head_learns_and_conditions_leave_no_trace(data, family):
    """Colour alone decides the class, so even random features should do well, with or without position."""
    backbone = tiny(family)
    before = {k: v.clone() for k, v in backbone.model.state_dict().items()}
    head = scenes.fit_head(backbone, data, batch_size=4)
    assert np.array_equal(head.w, scenes.fit_head(backbone, data, batch_size=4).w)  # same seed, same head
    intact, off = (scenes.predict(backbone, data, head, c, batch_size=4) for c in ("intact", "off"))
    value, error = scenes.summarise(intact)["pixel_accuracy"]
    assert value > 60 and 0 < error < 10  # chance is 33
    assert not np.array_equal(intact["counts"], off["counts"])
    known = (data.labels["val"] > 0).sum((1, 2))
    assert np.array_equal(intact["counts"][:, 1].sum(1), known) and np.array_equal(off["counts"][:, 2].sum(1), known)
    pair = scenes.predict(backbone, data, [head, head], batch_size=4)
    assert all(np.array_equal(p["counts"], intact["counts"]) for p in pair)
    assert scenes.compare(intact, intact) == {"miou": (0.0, 0.0), "pixel_accuracy": (0.0, 0.0)}
    assert all(torch.equal(v, before[k]) for k, v in backbone.model.state_dict().items())


def test_prepare_from_archive(tmp_path, monkeypatch):
    rng = np.random.default_rng(5)
    remote, wanted = tmp_path / "ADEChallengeData2016.zip", {}
    with zipfile.ZipFile(remote, "w") as archive:
        for part, n in (("training", 70), ("validation", 3)):
            for i in range(n):
                shape = tuple(rng.integers(40, 90, 2))
                image = rng.integers(0, 255, shape if i == 1 else (*shape, 3), np.uint8)  # one is grey
                label = np.full(shape, i % 151, np.uint8)
                for folder, array, kind in (("images", image, "jpg"), ("annotations", label, "png")):
                    stream = io.BytesIO()
                    Image.fromarray(array).save(stream, {"jpg": "JPEG", "png": "PNG"}[kind])
                    name = f"ADEChallengeData2016/{folder}/{part}/ADE_{part}_{i:08d}.{kind}"
                    archive.writestr(name, stream.getvalue())
                wanted[part, i] = i % 151
    monkeypatch.setattr(scenes, "URL", f"file://{remote}")
    monkeypatch.setattr(scenes, "SHA1", hashlib.sha1(remote.read_bytes()).hexdigest())
    data = scenes.load(tmp_path / "ade", size=320)
    assert data.size == 320 and data.images["train"].shape == (70, 320, 320, 3)
    assert data.labels["train"].shape == (70, 320, 320) and data.labels["val"].shape == (3, 448, 448)
    for part, long in scenes.PARTS.items():
        assert all((data.labels[part][i] == wanted[long, i]).all() for i in range(len(data.labels[part])))
    assert (data.images["train"].reshape(70, -1).max(1) > 0).all()


def test_runner_record(data, tmp_path, monkeypatch, capsys):
    backbone = tiny("rope")
    monkeypatch.setattr(run_scenes, "load_backbone", lambda name: backbone)
    carried = None if data.size == 224 else scenes.fit_head(backbone, data, batch_size=4)
    run_scenes.run("naver", data, tmp_path, batch_size=4, carried=carried)
    saved = json.loads(next(tmp_path.glob("*.json")).read_text())
    run_scenes.show(saved)
    assert "PASS backbone unchanged" in capsys.readouterr().out
    expected = {"own/intact", "own/off", "own/from_6"}
    expected |= {"own/off_refit"} if data.size == 224 else {"224/intact", "224/off", "224/from_6"}
    assert set(saved["results"]) == set(saved["class_iou"]) == expected
    assert (tmp_path / "heads" / scenes.head_name("naver", data.size)).exists()
    monkeypatch.setattr("sys.argv", ["tables", str(tmp_path)])
    tables.main()
    out = capsys.readouterr().out
    assert f"### Scene parsing on ADE20K ({data.size} px)" in out and "Backbone unchanged: 1 of 1" in out
    for value in (saved["results"]["own/intact"], saved["cost"]["own/from_6"]):
        assert tables.pm(value["miou"]) in out


def test_refit_under_recovery(data, tmp_path, monkeypatch, capsys):
    backbone = tiny("rope")
    monkeypatch.setattr(run_scenes, "load_backbone", lambda name: backbone)
    monkeypatch.setattr(scenes, "load", lambda root, size: data)
    arguments = ["run_scenes", "--models", "naver", "--out", str(tmp_path), "--size", str(data.size)]
    monkeypatch.setattr("sys.argv", [*arguments, "--refit", "from_6", "--batch-size", "4"])
    run_scenes.main()
    assert "PASS backbone unchanged" in capsys.readouterr().out
    stem = "naver_refit_from_6" if data.size == 224 else f"naver_{data.size}_refit_from_6"
    saved = json.loads((tmp_path / "scenes" / f"{stem}.json").read_text())
    head = scenes.fit_head(backbone, data, "from_6", batch_size=4)
    direct = scenes.predict(backbone, data, head, "from_6", batch_size=4)
    with np.load(tmp_path / "scenes" / "outputs" / f"{stem}.npz") as arrays:
        assert np.array_equal(arrays["from_6_refit"], direct["counts"])
    monkeypatch.setattr("sys.argv", ["tables", str(tmp_path / "scenes")])
    tables.main()
    assert tables.pm(saved["results"]["from_6_refit"]["miou"]) in capsys.readouterr().out


@pytest.mark.parametrize("name", run_scenes.MODELS)
def test_the_shipped_heads_load(name):
    for size in (224, 448):
        head = scenes.load_head(name, size)
        assert head.w.shape[0] == head.b.shape[0] == scenes.CLASSES and np.isfinite(head.w).all()
