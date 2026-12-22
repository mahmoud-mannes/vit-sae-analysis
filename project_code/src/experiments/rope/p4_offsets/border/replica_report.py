"""CPU replay of locked contrasts and exploratory patch-to-CLS substitutions."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

if __package__:
    from .report import MODELS, save_csv, stats
else:
    from report import MODELS, save_csv, stats

HEADS = ("pool", "prefix", "natural_box", "tile_box")
CONTROLS = ("middle", "adjacent")
EDGE = ("outer_cost", "extra_cost", "global_cost", "copy_gain", "over_control",
        "over_opposite", "specificity")
DIRECTION = ("tables", "col", "negative_row", "clean_over_row", "col_over_row")


def load(folder, key):
    with np.load(folder / (key + ".npz"), allow_pickle=False) as z:
        data = dict(z)
    if any(not np.isfinite(t).all() for t in data.values()):
        raise ValueError(f"Nonfinite {key}")
    return data


def audit_split(info):
    parts = info["parts"]
    sizes = dict(train=768, dev=192, test=768, pilot=768, original=768)
    seen = set()
    for part, n in sizes.items():
        ids = set(parts[part])
        if len(ids) != n or len(parts[part]) != n or seen.intersection(ids):
            raise ValueError("Overlapping split or duplicate ID")
        seen.update(ids)
    hashes = info["decoded_sha256"]
    if not seen.issubset(hashes) or len(hashes) != 4032 or len(set(hashes.values())) != 4032:
        raise ValueError("Duplicate pixels or missing input hashes")


def delta(v, h):
    if v.shape != (768, 2, 4, 2):
        raise ValueError("Expected two placements and four readouts")
    y = v[:, :, h, 0].astype(float)
    return 700 * (y[:, 1] - y[:, 0])


def control_contrasts(x, group):
    y = {k.removeprefix(group + "_"): v for k, v in x.items() if k.startswith(group + "_")}
    row = y["row_inner"] - y["row_outer"]
    col = y["col_inner"] - y["col_outer"]
    return dict(
        outer_cost=x["native"] - y["row_outer"],
        control_cost=x["native"] - y["row_inner"],
        extra_cost=row,
        wrong_axis=col,
        specificity=row - col,
        global_cost=x["native"] - x["global"],
        copy_gain=y["copy_outer"] - x["global"],
        over_control=y["copy_outer"] - y["copy_inner"],
        over_opposite=y["copy_outer"] - y["copy_opposite"],
        matched_copy_gain=y["matched_outer"] - x["global"],
        matched_over_control=y["matched_outer"] - y["matched_inner"],
        matched_over_opposite=y["matched_outer"] - y["matched_opposite"],
    )


def signs(x):
    positive = x["tables"] > 0
    return dict(
        n=len(positive),
        initially_positive=int(positive.sum()),
        reversed_row=int((positive & (x["row"] < 0)).sum()),
        reversed_col=int((positive & (x["col"] < 0)).sum()),
        reversed_row_only=int((positive & (x["row"] < 0) & (x["col"] > 0)).sum()),
    )


def metrics(folder, model):
    rows = []
    for group in CONTROLS:
        for axis in ("row", "col"):
            for block in (6, 7, 8):
                vals = []
                for band in ("outer", "inner"):
                    data = load(folder, f"{group}_{axis}_{band}")
                    vals.append(float(np.sqrt(data[f"head2_{block}"].astype(float).mean())))
                if min(vals) <= 0:
                    raise ValueError("No output perturbation")
                rows.append(dict(model=model, control=group, axis=axis, block=block,
                                 outer=vals[0], comparison=vals[1], ratio=max(vals)/min(vals)))
    return rows


def replay(raw, output, models=MODELS):
    audit_split(json.loads((raw / "translation.json").read_text()))
    rows, diagnostics, decision, counts = [], [], {}, []
    for name in models:
        folder = raw / name
        manifest = json.loads((folder / "manifest.json").read_text())
        if (manifest["name"] != name or not (folder / "complete.json").exists()
                or manifest["sha256"]["translation.json"] != hashlib.sha256(
                    (raw / "translation.json").read_bytes()).hexdigest()):
            raise ValueError("Incomplete model or split mismatch")
        pred = {}
        for path in sorted(folder.glob("*.npz")):
            saved = load(folder, path.stem)
            if "pred" in saved:
                pred[path.stem] = saved["pred"]
        for group in CONTROLS:
            np.testing.assert_allclose(pred[group + "_copy_identity"], pred["global"],
                                       atol=1e-6, rtol=0)
        if name == "naver":
            np.testing.assert_allclose(pred["read_self"], pred["row"], atol=1e-6, rtol=0)
            for k, v in pred.items():
                if k.startswith("read_"):
                    np.testing.assert_allclose(v[:, :, [0, 2, 3]], pred["row"][:, :, [0, 2, 3]],
                                               atol=1e-6, rtol=0)
        target = load(folder, "target")
        np.testing.assert_allclose(np.diff(target["center"][:, :, 0], axis=1),
                                   2/14, atol=1e-6, rtol=0)
        sizes = metrics(folder, name)
        diagnostics.extend(sizes)
        result = {}
        for h, head in enumerate(HEADS):
            def add(group, data):
                summary = stats(data)
                rows.extend(dict(model=name, head=head, group=group, term=k, **v)
                            for k, v in summary.items())
                return summary

            x = {k: delta(v, h) for k, v in pred.items()}
            s = add("movement", x)
            counts.append(dict(model=name, head=head, **signs(x)))
            checks = s["native"]["above_3se"] and abs(s["off"]["mean"]) <= 0.01
            direct = add("direction", dict(
                tables=x["tables"], col=x["col"], negative_row=-x["row"],
                clean_over_row=x["tables"] - x["row"], col_over_row=x["col"] - x["row"],
            ))
            result[head] = dict(controls=checks, direction=checks and
                                all(direct[k]["above_3se"] for k in DIRECTION))
            for group in CONTROLS:
                vals = add(group, control_contrasts(x, group))
                matched = max(v["ratio"] for v in sizes if v["control"] == group) <= 1.05
                failed = [k for k in EDGE if not vals[k]["above_3se"]]
                result[head][group] = dict(passed=checks and matched and not failed,
                                           matched=matched, failed=failed)
            result[head]["outermost"] = all(result[head][g]["passed"] for g in CONTROLS)
            if head in ("natural_box", "tile_box"):
                valid = target["valid"].astype(bool)
                truth = target["center"][:, :, 0]
                add("vertical_mae_patches", {
                    k: 14 * np.abs(v[:, :, h, 0].astype(float) - truth).mean(1)[valid]
                    for k, v in pred.items() if not k.startswith(("read_", "cross_"))
                })
            if name == "naver" and head in ("pool", "prefix"):
                effects = {k + "_gain": y - x["row"] for k, y in x.items()
                           if k.startswith(("read_", "cross_"))}
                effects["patches_over_prefix"] = x["cross_patches"] - x["cross_prefix"]
                effects["patches_over_opposite"] = x["cross_patches"] - x["cross_opposite"]
                effects["values_over_keys"] = x["read_v"] - x["read_k"]
                for k in ("k", "v", "kv"):
                    effects[k + "_over_opposite"] = x["read_" + k] - x["read_" + k + "_opposite"]
                add("exploratory", effects)
        decision[name] = result
    output.mkdir(parents=True, exist_ok=True)
    save_csv(output / "effects.csv", rows)
    save_csv(output / "rms.csv", diagnostics)
    save_csv(output / "signs.csv", counts)
    (output / "decision.json").write_bytes(
        (json.dumps(decision, indent=2, allow_nan=False) + "\n").encode()
    )
    return decision


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    args = parser.parse_args()
    results = replay(args.raw, args.output, args.models)
    print(json.dumps({k: v["pool"] for k, v in results.items()}, indent=2))
