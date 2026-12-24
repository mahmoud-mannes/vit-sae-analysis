"""Audit the W7 Pets control correction on CPU and build the replacement tables.

Only NumPy and the two sets of saved results are needed. This reads all 360
matched conditions, resolving 233 to new files and 127 to their original files.
"""

import argparse
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

if __package__:
    from . import w7_dense_replay as replay
    from . import w7_union_controls as union
    from .w7_dense_tables import write_csv
else:
    import w7_dense_replay as replay
    import w7_union_controls as union
    from w7_dense_tables import write_csv


def masked_draws(log_stats, targets, excluded):
    """Independently replay seed 0 with a mask on the original dictionary IDs."""
    candidates = np.flatnonzero(~np.isin(np.arange(len(log_stats)), list(excluded)))
    stats = log_stats[candidates]
    scaled = (log_stats - stats.mean(0)) / (stats.std(0) + 1e-8)
    orders = []
    for target in targets:
        distances = np.linalg.norm(scaled[candidates] - scaled[target], axis=1)
        orders.append(candidates[np.argsort(distances)])
    rng = np.random.default_rng(0)
    draws = []
    for _ in range(5):
        draw = []
        for order in orders:
            # W7 inspects the first 30 neighbours, widening only if all are taken.
            pool = [c for c in order[:30] if c not in draw][:10]
            if not pool:
                pool = [c for c in order if c not in draw][:10]
            draw.append(int(rng.choice(pool)))
        draws.append(draw)
    return draws


def match_distances(log, excluded, target, draws):
    """Compare old and new matches under one common W7 feature scaling."""
    eligible = np.ones(len(log), dtype=bool)
    eligible[list(excluded)] = False
    scale = log[eligible].std(axis=0) + 1e-8
    diff = (log[draws] - log[target]) / scale
    return np.linalg.norm(diff, axis=2).mean(1)


def verify_plan(folder, source, patch, axis, tag):
    """Audit calibration, the exclusion set and unchanged draws without a GPU."""
    ref = source[axis]["saes"][tag]
    target = ref["positional_features"]
    excluded = set(source["both"]["saes"][tag]["positional_features"])
    row_col = [source[a]["saes"][tag]["positional_features"] for a in union.AXES]
    replay.check(excluded == set().union(*row_col), axis, tag, "union mismatch")
    old = ref["matched_draws"]
    overlap = [sorted(excluded.intersection(draw)) for draw in old]
    affected = [i for i, ids in enumerate(overlap) if ids]
    model = source[axis]["model"]
    m = patch["saes"][tag]
    replay.check(
        m["excluded_union"] == sorted(excluded) and m["positional_features"] == target,
        axis,
        tag,
        "target set changed",
    )
    replay.check(m["replaced_indices"] == affected, axis, tag, "unexpected draw schedule")
    stats_file = folder / "matching" / f"{model}_{tag}.npz"
    replay.check(
        m["matching_stats"] == stats_file.relative_to(folder).as_posix()
        and replay.sha(stats_file) == m["matching_sha256"],
        stats_file,
        "statistics digest",
    )
    with np.load(stats_file, allow_pickle=False) as data:
        fire, mass = data["fire"], data["mass"]
        replay.check(
            np.array_equal(data["rows"], ref["latent_calibration_source_rows"]), tag, "calibration IDs"
        )
    replay.check(
        fire.shape == mass.shape == (768 * ref["expansion"],)
        and np.isfinite(fire).all()
        and np.isfinite(mass).all(),
        tag,
        "calibration statistics",
    )
    for stats, indices, key in [
        (fire, target, "fire_pos"),
        (mass, target, "mass_pos"),
        (fire, old[0], "fire_matched0"),
    ]:
        replay.check(np.array_equal(stats[indices], ref["latent_stats"][key]), model, axis, tag, key)
    new = m["matched_draws"]
    replay.check(len(old) == len(new) == 5, tag, "draw count")
    log = np.stack([np.log(fire + 1e-6), np.log(np.abs(mass) + 1e-8)], axis=1)
    replay.check(masked_draws(log, target, target) == old, model, axis, tag, "original draw IDs")
    restricted = masked_draws(log, target, excluded)
    for i, draw in enumerate(new):
        replay.check(
            len(draw) == len(target) == len(set(draw))
            and min(draw) >= 0
            and max(draw) < len(fire)
            and not excluded.intersection(draw),
            model,
            axis,
            tag,
            i,
            "invalid draw",
        )
        expected = restricted[i] if i in affected else old[i]
        replay.check(draw == expected, model, axis, tag, i, "replacement mismatch")
    dist_old = match_distances(log, excluded, target, old)
    dist_new = match_distances(log, excluded, target, new)
    return [
        {
            "model": model,
            "axis": axis,
            "sae": tag,
            "draw": i,
            "selection": "union_rerun" if overlap[i] else "original_clean",
            "target_count": len(target),
            "union_count": len(excluded),
            "old_overlap": len(overlap[i]),
            "new_overlap": len(excluded.intersection(new[i])),
            "old_mean_distance": dist_old[i],
            "new_mean_distance": dist_new[i],
            "old_ids": " ".join(map(str, old[i])),
            "new_ids": " ".join(map(str, new[i])),
        }
        for i in range(5)
    ]


def estimates(data, task, key):
    """Return scalar and paired bootstrap values, or scalar and per-image values."""
    item = data[task][key]
    if task == "segmentation":
        return item
    values = item.astype(np.float64)
    return float(values.mean()), values


def paired(first, second, task):
    scale = 1.0 if task == "segmentation" else len(first[1]) ** 0.5
    return first[0] - second[0], (first[1] - second[1]).std(ddof=1) / scale


def metric_rows(index, control, previous, positional, intact):
    """Positive control-minus-edit contrasts favor the control on higher-is-better measures."""
    for task, metrics in control.items():
        for key in metrics:
            new, old, edit, base = [
                estimates(data, task, key) for data in (control, previous, positional, intact)
            ]
            difference, paired_se = paired(new, edit, task)
            change, change_se = paired(new, old, task)
            loss, loss_se = paired(base, new, task)
            yield {
                **index,
                "task": task,
                "metric": key,
                "control": new[0],
                "original_control": old[0],
                "positional": edit[0],
                "control_minus_positional": difference,
                "paired_se": paired_se,
                "control_change": change,
                "change_se": change_se,
                "intact_minus_control": loss,
                "intact_minus_control_se": loss_se,
            }


def pooled_rows(model, axis, tag, controls, edit, preserved):
    """Average plain draws within source. Treat draw 0 with error as a separate comparison."""
    replay.check(len(controls) == (1 if preserved else 5), model, axis, tag, "group size")
    for motion in ("row", "column"):
        name = "tracking_pooled_y" if motion == "row" else "tracking_pooled_x"
        previous, corrected = (
            np.stack([pair[index]["placement"][name] for pair in controls]).astype(float) for index in (0, 1)
        )
        old, new = previous.mean(0), corrected.mean(0)
        delta = new - old
        positional = edit["placement"][name].astype(float)
        cost = new - positional
        # Compute absolute error per move before averaging across draws.
        error = np.abs(corrected - 100).mean(0)
        error_change = error - np.abs(previous - 100).mean(0)
        error_cost = np.abs(positional - 100) - error
        row = {
            "model": model,
            "axis": axis,
            "sae": tag,
            "group": "draw0_err" if preserved else "plain_mean5",
            "motion": motion,
            "same_axis": motion == axis,
            "original_control": old.mean(),
            "control": new.mean(),
            "control_change": delta.mean(),
            "change_se": delta.std(ddof=1) / np.sqrt(len(delta)),
            "control_minus_positional": cost.mean(),
            "paired_se": cost.std(ddof=1) / np.sqrt(len(cost)),
            "absolute_error_change": error_change.mean(),
            "absolute_error_change_se": error_change.std(ddof=1) / np.sqrt(len(error_change)),
            "positional_error_minus_control": error_cost.mean(),
            "error_paired_se": error_cost.std(ddof=1) / np.sqrt(len(error_cost)),
        }
        yield row, np.stack([cost, error_cost])


def specificity_rows(costs):
    """Within the same motion and source, contrast matched-adjusted effects of the two edits."""
    for (model, tag, group, motion), by_axis in costs.items():
        other = "column" if motion == "row" else "row"
        difference = by_axis[motion] - by_axis[other]
        signed, absolute = difference.mean(axis=1)
        signed_se, absolute_se = difference.std(axis=1, ddof=1) / np.sqrt(difference.shape[1])
        yield {
            "model": model,
            "sae": tag,
            "group": group,
            "motion": motion,
            "target_minus_other_tracking_cost": signed,
            "paired_se": signed_se,
            "target_minus_other_absolute_error_cost": absolute,
            "error_paired_se": absolute_se,
        }


def reader(boot, hashes, labels):
    """Resolve and pair by source ID and task before computing any difference."""

    @lru_cache(maxsize=16)
    def read(path, digest):
        replay.check(replay.sha(path) == digest, path, "SHA-256")
        with np.load(path, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        replay.check(set(arrays) == set(replay.SCHEMA), path, "schema")
        for field, x in arrays.items():
            replay.check(x.shape == replay.SCHEMA[field] and np.isfinite(x).all(), path, field)
            if field.endswith(("rows", "target", "guess", "shift")):
                replay.check(np.array_equal(labels.setdefault(field, x), x), path, "unpaired", field)
        pixels = arrays["segmentation__confusion"].reshape(-1, 2, 2).sum(2)
        replay.check(np.array_equal(labels.setdefault("pixels", pixels), pixels), path, "pixel counts")
        return replay.replay(arrays, boot)

    def existing(ref, name):
        path = replay.BASE / "outputs" / Path(ref["output_arrays"][name]).name
        return read(path, hashes["outputs/" + path.name])

    return read, existing


def audit(folder, destination, models):
    hashes = {
        name: digest
        for digest, name in (
            line.split(maxsplit=1)
            for line in (replay.BASE / "provenance/results.sha256").read_text().splitlines()
        )
    }
    n = replay.SIZES["segmentation"]
    boot = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=2000).astype(float)
    read, existing = reader(boot, hashes, {})
    selection = []
    index = []
    rows = []
    pooled = []
    costs = {}
    errors = []
    for model in models:
        source = union.sources(model)
        for axis in ("both", *union.AXES):
            ref = source[axis]
            stem = f"pets_{model}_224_{axis}_union"
            patch = {}
            expected = set()
            if axis != "both":
                patch = json.loads((folder / (stem + ".json")).read_bytes())
                replay.check(
                    patch["source"] == ref["result_file"]
                    and patch["head_digest"] == ref["head_digest"]
                    and patch["source_sha256"] == hashes[Path(ref["result_file"]).name]
                    and patch["selection"] == union.SELECTION
                    and patch["axis"] == axis
                    and patch["model"] == model,
                    stem,
                    "source reference",
                )
            intact = existing(ref, "intact")
            for tag, suffix in zip(replay.SAES, replay.SUFFIX):
                if patch:
                    selection.extend(verify_plan(folder, source, patch, axis, tag))
                excluded = set(source["both"]["saes"][tag]["positional_features"])
                groups = {False: [], True: []}
                for i, draw in enumerate(ref["saes"][tag]["matched_draws"]):
                    replace = bool(excluded.intersection(draw))
                    replay.check(not replace or axis != "both", model, tag, "unexpected both-axis overlap")
                    for preserve in [False, True] if i == 0 else [False]:
                        ending = ("_err" if preserve else "") + suffix
                        name = f"rand_matched_{i}" + ending
                        pos_name = "pos_zero" + ending
                        original = existing(ref, name)
                        positional = existing(ref, pos_name)
                        if replace:
                            expected.add(name)
                            result = patch["conditions"][name]
                            replay.check(
                                result["sae"] == tag
                                and result["draw"] == i
                                and result["error_preserved"] == preserve
                                and result["images_scored"] == replay.SIZES,
                                stem,
                                name,
                                "condition",
                            )
                            file = f"outputs/{stem}__{name}.npz"
                            replay.check(result["file"] == file, stem, name, "path")
                            corrected = read(folder / file, result["sha256"])
                            errors.extend(replay.compare(corrected, result["metrics"], stem + "/" + name))
                            path = union.OUT.relative_to(replay.ROOT).as_posix() + "/" + file
                        else:
                            corrected = original
                            path = ref["output_arrays"][name]
                        key = {
                            "model": model,
                            "axis": axis,
                            "sae": tag,
                            "condition": name,
                            "selection": "union_rerun" if replace else "original_clean",
                        }
                        index.append(
                            {**key, "control_file": path, "positional_file": ref["output_arrays"][pos_name]}
                        )
                        rows.extend(metric_rows(key, corrected, original, positional, intact))
                        groups[preserve].append((original, corrected))
                if patch:
                    for preserve, controls in groups.items():
                        name = ("pos_zero_err" if preserve else "pos_zero") + suffix
                        edit = existing(ref, name)
                        for row, values in pooled_rows(model, axis, tag, controls, edit, preserve):
                            pooled.append(row)
                            key = (model, tag, row["group"], row["motion"])
                            costs.setdefault(key, {})[axis] = values
            if patch:
                replay.check(set(patch["conditions"]) == expected, stem, "replacement inventory")
        print(f"Checked {model}", flush=True)

    status = Counter(v["selection"] for v in index)
    if tuple(models) == tuple(replay.MODELS):
        replay.check(
            status == {"union_rerun": 233, "original_clean": 127} and len(selection) == 200,
            "unexpected full run counts",
            status,
        )
        replay.check(len(list((folder / "outputs").glob("*.npz"))) == 233, "extra output")
        replay.check(len(list((folder / "matching").glob("*.npz"))) == 20, "extra statistics")
        replay.check(len(pooled) == 160 and len(costs) == 80 and len(rows) == 10440, "incomplete tables")
    destination.mkdir(parents=True, exist_ok=True)
    write_csv(destination / "index.csv", index)
    write_csv(destination / "matching.csv", selection)
    write_csv(destination / "contrasts.csv", rows)
    write_csv(destination / "pooled_tracking.csv", pooled)
    write_csv(destination / "adjusted_specificity.csv", list(specificity_rows(costs)))
    primary = [
        r
        for r in rows
        if r["axis"] != "both"
        and r["condition"].startswith("rand_matched_0_err")
        and r["metric"] in ("miou", "tracking_pooled_y", "tracking_pooled_x")
    ]
    write_csv(destination / "single_axis_draw0_err.csv", primary)
    print(f"{dict(status)}, {len(errors)} metric/SE pairs, max replay error {max(errors):.3g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=union.OUT)
    parser.add_argument("--tables", type=Path, default=union.OUT / "tables")
    parser.add_argument("--models", nargs="+", choices=replay.MODELS, default=replay.MODELS)
    args = parser.parse_args()
    audit(args.input, args.tables, args.models)
