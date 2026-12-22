"""Placement on the shared 224 px task. Run with PR 12's frozen heads."""
import argparse
import json
from pathlib import Path

import numpy as np
import timm
import torch
from safetensors.torch import load_file

from dense_prediction import pets, suite
from dense_prediction.backbones import Backbone
from . import environment
from .attention import MODELS
from .border.core import Controller
from .run import checkpoint, lock_run, save_json
from .spatial import WEIGHTS, sha

HERE = Path(__file__).parent
FLIPS = {6: 1., 7: 1., 8: 1.}


def edits(name, fixed):
    def context(mode, axis=None):
        def enter(model):
            c = Controller(model, name, fixed, mode)
            if axis is not None:
                c.edit(axis=axis, scales=FLIPS)
            return c.active()
        return enter
    return dict(intact="intact", sham=context("native"), row=context("native", 0),
                col=context("native", 1), off="off", from_6="from_6", tables=context("tables"),
                table_row=context("tables", 0), table_col=context("tables", 1))


def report(outputs, heads, ref):
    summary = {k: suite.summarise("placement", o, heads) for k, o in outputs.items()}
    for arm in ("intact", "sham", "off", "from_6"):
        for metric, (value, _) in summary[arm].items():
            if metric.startswith("tracking_"):
                target = (summary["intact"] if arm == "sham" else ref[arm]["placement"])
                if abs(value - target[metric][0]) > .1:
                    raise ValueError((arm, metric, value, target[metric][0]))
    pairs = {}
    for stem, base in [("", "intact"), ("table_", "tables")]:
        for key, flip, alt in [("y", "row", "col"), ("x", "col", "row")]:
            a, b = outputs[stem + flip], outputs[stem + alt]
            cost = suite.compare("placement", outputs[base], a, heads)
            extra = suite.compare("placement", b, a, heads)
            for read in ("pooled", "prefix"):
                m = f"tracking_{read}_{key}"
                v, se = summary["intact"][m]
                usable = v >= 25 and v > 3 * se
                passes = usable and all(x[m][0] > 3 * x[m][1] for x in (cost, extra))
                pairs[stem + read + "_" + key] = dict(cost=cost[m], extra=extra[m],
                                                       usable=bool(usable), passes=bool(passes))
    return dict(metrics=summary, paired=pairs, primary=all(pairs["pooled_" + k]["passes"]
                                                          for k in ("y", "x")))


def run(inputs, folder, name, data):
    status = environment.inspect()
    if status["mismatches"]:
        raise RuntimeError(status)
    heads = suite.load_heads(name)
    ref_file = suite.HEADS.parent / (name + ".json")
    ref = json.loads(ref_file.read_text())
    weights, digest = WEIGHTS[name]
    if heads.digest() != ref["heads"] or sha(inputs / weights) != digest:
        raise ValueError("Frozen head or model mismatch")
    model = timm.create_model(MODELS[name], pretrained=False, dynamic_img_size=True)
    model.load_state_dict(load_file(inputs / weights), strict=True)
    cfg = timm.data.resolve_model_data_config(model)
    backbone = Backbone(name, model.cuda(), "timm", "rope", tuple(cfg["mean"]), tuple(cfg["std"]))
    tables = HERE / "border/references" / name / "tables_intact.npz"
    with np.load(tables) as z:
        fixed = {int(i): torch.as_tensor(v, device="cuda") for i, v in z.items()}
    files = [Path(__file__), HERE / "attention.py", HERE / "border/core.py", HERE / "NATIVE_CLS.md",
             Path(suite.__file__), Path(pets.__file__), Path(suite.__file__).with_name("backbones.py"),
             ref_file, tables, pets.default_root() / "pets.json"]
    lock_run(folder, dict(name=name, weights=digest, heads=heads.digest(), env=status["loaded"],
                           files={f.name: sha(f) for f in files}))
    results = {}
    for key, edit in edits(name, fixed).items():
        def score():
            return suite.do_dense_prediction(backbone, "placement", edit, data, heads)["output"]
        out = checkpoint(folder, key, score)
        np.testing.assert_array_equal(out["rows"], data.rows("test", 1000, valid_only=True))
        if len(out["rows"]) != 1000:
            raise ValueError("Wrong paired sample")
        results[key] = out
        metrics = suite.summarise("placement", out, heads)
        print(name, key, *(round(metrics["tracking_pooled_" + a][0], 3) for a in "yx"), flush=True)
    save_json(folder / "summary.json", report(results, heads, ref["results"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = pets.load()
    for name in MODELS:
        run(args.inputs, args.output / name, name, data)
