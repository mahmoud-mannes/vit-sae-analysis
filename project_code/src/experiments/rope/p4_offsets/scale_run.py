"""Isolate the reference grid in Naver ViT-B with PR 14 frozen placement heads."""
import argparse
import json
from contextlib import contextmanager, nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np
import timm
import torch
from safetensors.torch import load_file

from dense_prediction import backbones, pets, suite
from . import environment
from .attention import MODELS
from .run import checkpoint, digest, lock_run, save_json
from .spatial import WEIGHTS, sha

HERE = Path(__file__).parent
REVISION = "8b0173ac051c34f8ced2d2a8b86e37c172422a3b"
GRIDS = {"native": None, "both": (14, 14), "row": (14, 28), "col": (28, 14)}


@contextmanager
def scale(rope, mode):
    if (rope.ref_feat_shape is not None or rope.bands is None or rope.in_pixels
            or rope.grid_offset != 0. or rope.grid_indexing != "xy"):
        raise ValueError("Expected the native dynamic Naver phase generator")
    with patch.object(rope, "ref_feat_shape", GRIDS[mode]):
        yield


def check_phases(rope):
    base = rope.get_embed((14, 14)).reshape(14, 14, 128)
    native = rope.get_embed((28, 28)).reshape(28, 28, 128)
    with scale(rope, "both"):
        both = rope.get_embed((28, 28)).reshape_as(native)
    torch.testing.assert_close(both[::2, ::2], base, rtol=0, atol=2e-6)
    for mode in ("row", "col"):
        with scale(rope, mode):
            t = rope.get_embed((28, 28)).reshape_as(native)
        # Verify every index, independently of the internal ordering of xy channels.
        if mode == "row":
            expected = both[:, :1] + native[:1] - native[0, 0]
        else:
            expected = native[:, :1] + both[:1] - native[0, 0]
        torch.testing.assert_close(t, expected, rtol=0, atol=3e-6)
    torch.testing.assert_close(rope.get_embed((28, 28)), native.flatten(0, 1), rtol=0, atol=0)


def intervention(backbone, mode, recovery):
    @contextmanager
    def active(model):
        if model is not backbone.model:
            raise ValueError("Wrong backbone")
        early = backbones.rope_off(backbone, range(6)) if recovery else nullcontext()
        with early, scale(model.rope, mode):
            yield
    return active


def evaluate(bb, data, heads, mode, recovery):
    out = suite.predict(bb, data, heads, ("placement",), intervention(bb, mode, recovery),
                        batch_size=64)
    packed = {}
    for i, (head, obj) in enumerate(zip(heads, out, strict=True)):
        o = obj["placement"]
        np.testing.assert_array_equal(o["rows"], data.rows("test", 1000, valid_only=True))
        if len(o["rows"]) != 1000 or not np.isclose(o["shift"], 4 / 14):
            raise ValueError("Changed placement split or displacement")
        if not i:
            packed.update(rows=o["rows"], target=o["target"], shift=o["shift"])
        np.testing.assert_array_equal(o["target"], packed["target"])
        packed[f"pred_{i}"] = o["prediction"]
    return packed


def readout(o, heads):
    return [suite.summarise("placement", dict(rows=o["rows"], target=o["target"],
                shift=o["shift"], prediction=o[f"pred_{i}"]), head)
            for i, head in enumerate(heads)]


@torch.no_grad()
def run(inputs, out):
    status = environment.inspect()
    if status["mismatches"]:
        raise RuntimeError(status)
    filename, expected = WEIGHTS["naver"]
    if sha(inputs / filename) != expected:
        raise ValueError("Unexpected checkpoint")
    model = timm.create_model(MODELS["naver"], pretrained=False, dynamic_img_size=True)
    model.load_state_dict(load_file(inputs / filename), strict=True)
    cfg = timm.data.resolve_model_data_config(model)
    bb = backbones.Backbone("naver", model.cuda(), "timm", "rope", tuple(cfg["mean"]), tuple(cfg["std"]))
    check_phases(model.rope)
    data = {size: pets.load(size=size) for size in (224, 448)}
    heads = [suite.load_heads("naver", size) for size in data]
    ref = suite.HEADS.parent
    records = [ref / n for n in ("naver.json", "naver_448.json")]
    normal, high = [json.loads(f.read_text()) for f in records]
    anchors = {224: [normal], 448: [high["heads_224"], high]}
    if (heads[0].digest() != normal["heads"] or heads[0].digest() != high["heads_224"]["digest"]
            or heads[1].digest() != high["heads"]):
        raise ValueError("Wrong frozen heads")
    root = pets.default_root()
    files = [Path(__file__), HERE / "SCALE.md", HERE / "requirements.txt",
             Path(suite.__file__), Path(pets.__file__), Path(backbones.__file__), *records]
    lock_run(out, dict(revision=REVISION, environment=status["loaded"], weights=expected,
                       heads=[h.digest() for h in heads], files={p.name: sha(p) for p in files},
                       data=[sha(root / sub / "pets.json") for sub in ("", "448")], batch=64))
    scores, taps = {}, {}
    for size, ds in data.items():
        active_heads = heads[:1] if size == 224 else heads
        sample = bb.normalise(ds.images[ds.rows("test", 2)])
        taps[size] = bb.features(sample).clone()
        schedule = [("native", False)]
        if size == 448:
            schedule += [("both", False), ("row", False), ("col", False)]
        schedule += [("native", True)]
        if size == 448:
            schedule += [("both", True)]
        for mode, recovery in schedule:
            arm = "from_6" if recovery else "intact"
            key = f"s{size}_{arm}_{mode}"
            print("starting", key, flush=True)
            row = checkpoint(out, key, lambda: evaluate(bb, ds, active_heads, mode, recovery))
            summary = readout(row, active_heads)
            if mode == "native":
                for record, metrics in zip(anchors[size], summary, strict=True):
                    target = record["results"][arm]["placement"]
                    for k, (v, _) in metrics.items():
                        if k.startswith("tracking_") and abs(v - target[k][0]) > .1:
                            raise ValueError((key, k, v, target[k][0]))
            scores[key] = summary
            print(key, [[round(m["tracking_pooled_" + a][0], 3) for a in "yx"]
                        for m in summary], flush=True)
        torch.testing.assert_close(bb.features(sample), taps[size], rtol=0, atol=0)
    save_json(out / "summary.json", scores)
    print("native anchors and restoration verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("out", type=Path)
    run(**vars(parser.parse_args()))
