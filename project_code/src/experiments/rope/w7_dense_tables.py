"""Regenerate the six W7 Pets tables from the public JSON and NPZ files.

Run w7_dense_replay.py first to check the paired inputs and saved metrics.
Only the optional --output argument controls the destination.
"""

import argparse
import csv
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

if __package__:
    from .w7_dense_replay import AXES, BASE, EXPECTED, MODELS, SAES, SUFFIX, check, iou
else:
    from w7_dense_replay import AXES, BASE, EXPECTED, MODELS, SAES, SUFFIX, check, iou

KEYS = ["miou", "tracking_pooled_y", "tracking_pooled_x", "tracking_prefix_y", "tracking_prefix_x"]
TASKS = [("segmentation", KEYS[0])] + [("placement", name) for name in KEYS[1:]]


def row(records, field="estimate"):
    result = {}
    for task, k in TASKS:
        item = records[task][k]
        result[k] = item[field]
        result[k + "_se"] = item["standard_error"]
    return result


def per_source(path, boot):
    """Return global mIoU, its paired bootstrap samples and tracking per source image."""
    with np.load(path, allow_pickle=False) as z:
        c = z["segmentation__confusion"]
        p = z["placement__prediction"].astype(float)
        shift = float(z["placement__shift"])
    return (
        float(iou(c.sum(0))),
        iou(boot @ c.astype(float)),
        np.stack(
            [100 * (p[:, 2 * a + 1, r, a] - p[:, 2 * a, r, a]) / shift for r in (0, 1) for a in (0, 1)],
            axis=1,
        ),
    )


def paired(a, b, control=None):
    """Subtract predictions before computing the SE, including for differences of contrasts."""
    diffs = [x - y for x, y in zip(a, b)]
    if control is not None:
        c, d = control
        diffs = [difference - (x - y) for difference, x, y in zip(diffs, c, d)]
    estimate, draws, delta = diffs
    out = {"miou": estimate, "miou_se": draws.std(ddof=1)}
    for name, mean, se in zip(KEYS[1:], delta.mean(0), delta.std(0, ddof=1) / np.sqrt(len(delta))):
        out[name] = mean
        out[name + "_se"] = se
    return out


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for item in rows:
            w.writerow(
                {k: (f"{v:.8g}" if isinstance(v, (float, np.floating)) else v) for k, v in item.items()}
            )


def condition_reader(stem, boot):
    """Cache only the conditions of the current model and feature selection."""

    @lru_cache(maxsize=32)
    def read(name):
        return per_source(BASE / "outputs" / (stem + "__" + name + ".npz"), boot)

    return read


def summarize(out):
    out.mkdir(exist_ok=True, parents=True)
    scores = []
    pairs = []
    residual = []
    overlaps = []
    axes = []
    movement_errors = []
    n = 3669
    boot = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=2000).astype(float)
    for model in MODELS:
        single = {}
        feature_sets = {}
        for axis in AXES:
            stem = f"pets_{model}_224_{axis}_full"
            f = BASE / (stem + ".json")
            d = json.loads(f.read_bytes())
            feature_sets[axis] = d["saes"]
            check(len(d["conditions"]) == len(EXPECTED) and d.get("result_file"), stem)
            read = condition_reader(stem, boot)
            sc = {c: row(v["metrics"]) for c, v in d["conditions"].items()}
            for name, metrics in sc.items():
                placement = d["conditions"][name]["metrics"]["placement"]
                directions = {
                    key: v["estimate"] for key, v in placement.items() if key.startswith("direction_")
                }
                scores.append(dict(model=model, axis=axis, condition=name, **metrics, **directions))
            for tag, suf in zip(SAES, SUFFIX):
                key = {
                    "model": model,
                    "axis": axis,
                    "sae": tag,
                    "positional_latents": len(d["saes"][tag]["positional_features"]),
                }
                control = "rand_matched_0_err" + suf
                minus = "pos_zero_err" + suf
                pair = d["primary_pairwise_controls"][control + "_minus_" + minus]["metrics"]
                preserved = row(pair, field="difference")
                plain = row(
                    d["primary_pairwise_controls"]["rand_matched_0" + suf + "_minus_pos_zero" + suf][
                        "metrics"
                    ],
                    field="difference",
                )
                same = "pos_resample_samepos_err" + suf
                diff = "pos_resample_diffpos_err" + suf
                swap = paired(read(same), read(diff))
                for idx, metric in enumerate(KEYS[1:]):
                    a, b = [np.abs(read(name)[2][:, idx] - 100) for name in (same, diff)]
                    movement_errors.append(
                        dict(
                            **key,
                            metric=metric,
                            same_position_mae=a.mean(),
                            different_position_mae=b.mean(),
                            mae_reduction=(b - a).mean(),
                            paired_se=(b - a).std(ddof=1) / np.sqrt(len(a)),
                        )
                    )
                pe = (read(minus), read("pos_zero" + suf))
                rand = (read(control), read("rand_matched_0" + suf))
                if axis != "both":
                    single[axis, tag] = (pe[0], sc[minus])
                for label, values in [
                    ("add_error_to_pos_zero", paired(*pe)),
                    ("add_error_to_matched0", paired(*rand)),
                    ("added_error_pos_minus_matched0", paired(*pe, control=rand)),
                    ("pos_zero_minus_no_pe", paired(pe[1], read("embed_zero"))),
                    ("pos_zero_err_minus_no_pe", paired(pe[0], read("embed_zero"))),
                ]:
                    residual.append(dict(**key, contrast=label, **values))
                for contrast, result in [
                    ("matched0_minus_pos_zero", plain),
                    ("matched0_minus_pos_zero_err_preserved", preserved),
                    ("same_position_minus_different_position_err_preserved", swap),
                ]:
                    pairs.append(dict(**key, contrast=contrast, **result))
        for tag in SAES:
            sets = {a: set(feature_sets[a][tag]["positional_features"]) for a in AXES}
            check(sets["both"] == sets["row"] | sets["column"], model, tag, "union")
            for axis in AXES:
                s = feature_sets[axis][tag]
                for i, features in enumerate([s["uniform_draw"]] + s["matched_draws"]):
                    draw = set(features)
                    check(
                        not i or not (sets[axis] & draw), model, tag, axis, "matched control overlaps target"
                    )
                    overlaps.append(
                        {
                            "model": model,
                            "sae": tag,
                            "axis": axis,
                            "draw": "matched_" + str(i - 1) if i else "uniform",
                            "draw_size": len(draw),
                            "row_features": len(sets["row"]),
                            "column_features": len(sets["column"]),
                            "shared_features": len(sets["column"] & sets["row"]),
                            "overlap_target": len(sets[axis] & draw),
                            "overlap_row": len(sets["row"] & draw),
                            "overlap_column": len(sets["column"] & draw),
                            "overlap_union": len(sets["both"] & draw),
                            "ids_in_union": " ".join(map(str, sorted(draw & sets["both"]))),
                        }
                    )
            (r, rs), (c, cs) = single["row", tag], single["column", tag]
            effects = paired(c, r)
            axisrow = {
                "model": model,
                "sae": tag,
                "row_latents": len(sets["row"]),
                "column_latents": len(sets["column"]),
                "shared_latents": len(sets["row"] & sets["column"]),
                "row_edit_miou": rs["miou"],
                "column_edit_miou": cs["miou"],
            }
            for metric in KEYS[1:]:
                axisrow["row_edit_" + metric] = rs[metric]
                axisrow["column_edit_" + metric] = cs[metric]
                axisrow["other_edit_minus_matching_edit_" + metric] = effects[metric] * (
                    1 if metric.endswith("_y") else -1
                )
                axisrow["other_edit_minus_matching_edit_" + metric + "_se"] = effects[metric + "_se"]
            axes.append(axisrow)
    check(len(scores) == 885 and len(pairs) == 180 and len(residual) == 300, "tables")
    check(len(overlaps) == 360 and len(axes) == 20 and len(movement_errors) == 240, "axis tables")
    write_csv(out / "scores.csv", scores)
    write_csv(out / "contrasts.csv", pairs)
    write_csv(out / "residual.csv", residual)
    write_csv(out / "feature_overlap.csv", overlaps)
    write_csv(out / "axis_specificity.csv", axes)
    write_csv(out / "resampling_error.csv", movement_errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=BASE / "tables")
    summarize(parser.parse_args().output)
