"""Check W7 sufficiency results and rebuild the Pets and ImageNet tables with NumPy."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import w7_dense_replay as w7
    from .w7_decomposition_replay import load_condition
    from .w7_dense_tables import row, write_csv
else:
    import w7_dense_replay as w7
    from w7_decomposition_replay import load_condition
    from w7_dense_tables import row, write_csv


PETS = w7.ROOT / "results/runs/oxford_pets/dense_prediction/w7_sufficiency"
IMAGENET = w7.ROOT / "results/runs/imagenet1k_val/rope_interventions/w7_sufficiency"
TOP1_N = {"supervised": 5000, "deit3": 5000, "dino": 0, "sam": 1000, "augreg": 1000}
LABEL_HASH = {
    1000: "f7a91698cd92f618b9dc4eea058725876766526a29932596b988fcb6cb1686b1",
    5000: "e1665b4b1a2024a0a2ed7f198495ca516b5aa8a2009ddeca2d559f5bfc3b552c",
}
BASELINES = ("intact", "embed_zero")
TARGETS = ("exact", "row", "column")
CONDITIONS = set(BASELINES)
PAIRS = {}
for tag in w7.SAES:
    pos = f"restore_positional__{tag}"
    rand = f"restore_matched_random__{tag}"
    shuffled = f"restore_positional_shuffled__{tag}"
    CONDITIONS.update((pos, rand, shuffled))
    for left, right in (
        (pos, "embed_zero"),
        (rand, "embed_zero"),
        (pos, rand),
        (pos, shuffled),
        ("intact", pos),
    ):
        PAIRS[f"{left}_minus_{right}"] = left, right


def check_inventory(folder, count):
    files = [*folder.glob("*.json"), *(folder / "outputs").glob("*.npz")]
    manifest = (folder / "results.sha256").read_text().splitlines()
    actual = sorted(f"{w7.sha(f)}  {f.relative_to(folder).as_posix()}" for f in files)
    w7.check(len(actual) == count and sorted(manifest) == actual, folder, "SHA-256 inventory")


def read_run(folder, model, axis, features):
    dense = folder == PETS
    prefix = "pets" if dense else "imagenet1k"
    (source,) = folder.glob(f"{prefix}_{model}_224_{axis}_full_*.json")
    run = json.loads(source.read_bytes())
    p = run["protocol"]
    n = TOP1_N[model]
    w7.check(
        run["experiment"] == ("w7_dense_sufficiency" if dense else "w7_imagenet_sufficiency")
        and (run["model"], run["axis"], run["resolution"]) == (model, axis, 224)
        and run["result_file"] == source.relative_to(w7.ROOT).as_posix()
        and run["sae_configs"] == [[64, 5], [64, 8], [96, 5], [96, 8]]
        and set(run["saes"]) == set(w7.SAES)
        and set(run["conditions"]) == CONDITIONS
        and set(run["primary_pairwise_controls"]) == set(PAIRS)
        and set(run["output_arrays"]) == (CONDITIONS if dense or n else set())
        and p["pilot"] is False
        and p["latent_stat_images"] == 200
        and p["matched_draw"] == 0
        and "failure" not in run,
        source,
        "protocol",
    )
    if dense:
        reference = json.loads((folder.parent / f"{model}.json").read_bytes())
        w7.check(
            run["head_digest"] == reference["heads"]
            and run["checkpoint"] == reference["checkpoint"]
            and run["head_resolution"] == 224
            and p["evaluation_split"] == "test"
            and p["evaluation_limit"] is None
            and p["placement_limit"] is None,
            source,
            "Pets split or head",
        )
    else:
        count = max(1000, n)
        w7.check(
            p["accuracy_images"] == n
            and p["ssdc_images"] == p["probe_images"] == 1000
            and p["probe_layers"] == list(range(12))
            and p["probe_passes"] == 20
            and run["sampled_labels"] == {"count": count, "sha256": LABEL_HASH[count]},
            source,
            "ImageNet sampling",
        )
    for key, path in run["output_arrays"].items():
        expected = folder / "outputs" / f"{source.stem}__{key}.npz"
        w7.check(path == expected.relative_to(w7.ROOT).as_posix(), source, key, "path")
    for tag, sae in run["saes"].items():
        chosen = set(sae["positional_features"])
        control = sae["matched_random_features"]
        w7.check(chosen == features.setdefault((axis, tag), chosen), source, tag, "selection")
        w7.check(
            chosen
            and len(chosen) == len(sae["positional_features"]) == len(set(control)) == len(control)
            and features["both", tag].isdisjoint(control),
            source,
            tag,
            "matched control",
        )
    return run


def check_pets(run, shared, bootstrap):
    data, errors = {}, []
    for name, record in run["conditions"].items():
        w7.check(record["images_scored"] == w7.SIZES, name, "test counts")
        data[name] = load_condition(w7.ROOT / run["output_arrays"][name], shared, bootstrap)
        errors.extend(w7.compare(data[name], record["metrics"], name))
        yield name, row(record["metrics"])
    for key, (a, b) in PAIRS.items():
        metrics = run["primary_pairwise_controls"][key]["metrics"]
        errors.extend(w7.compare(data[a], metrics, key, data[b]))
        yield key, row(metrics, "difference")
    print(run["model"], run["axis"], len(errors), "Pets estimates and SEs, max error", max(errors))


def accuracy(values, estimate, se):
    values = values.astype(float) * 100
    np.testing.assert_allclose(
        [values.mean(), values.std(ddof=1) / np.sqrt(values.size)], [estimate, se], rtol=0, atol=1e-10
    )


def imagenet_row(top1, se, curve, probes):
    return {
        "top1_pct": top1,
        "top1_se": se,
        "ssdc_b11": curve[-1],
        **{f"{t}_b11_pct": 100 * probes[-1, j] for j, t in enumerate(TARGETS)},
    }


def check_imagenet(run):
    """Replay accuracy from correctness bits. Check geometry contrasts from saved layer scores."""
    n = TOP1_N[run["model"]]
    correct, curves, scores = {}, {}, {}
    for name, record in run["conditions"].items():
        top1 = se = None
        if n:
            path = w7.ROOT / run["output_arrays"][name]
            with np.load(path, allow_pickle=False) as z:
                labels, bits = z["labels"], z["correct"]
            w7.check(
                labels.shape == bits.shape == (n,)
                and np.isin(bits, [0, 1]).all()
                and hashlib.sha256(labels.tobytes()).hexdigest() == LABEL_HASH[n]
                and record["top1"]["images"] == n,
                path,
                "labels or correctness",
            )
            correct[name] = bits.astype(float)
            top1, se = record["top1"]["top1_percent"], record["top1"]["standard_error_percentage_points"]
            accuracy(correct[name], top1, se)
        else:
            w7.check(record["top1"] is None, name, "DINO has no classifier")
        curves[name] = np.asarray(record["ssdc_by_layer"])
        scores[name] = np.array(
            [[record["probes"][str(i)][t]["test_accuracy"] for t in TARGETS] for i in range(12)]
        )
        w7.check(
            curves[name].shape == (12,)
            and np.isfinite(curves[name]).all()
            and np.all((0 <= scores[name]) & (scores[name] <= 1)),
            name,
            "geometry",
        )
        np.testing.assert_array_equal(curves[name], record["ssdc_summary"]["scores"])
        yield name, imagenet_row(top1, se, curves[name], scores[name])
    for key, (a, b) in PAIRS.items():
        diff = run["primary_pairwise_controls"][key]
        top1 = se = None
        if n:
            top1 = diff["top1_difference_percentage_points"]
            se = diff["top1_paired_standard_error_percentage_points"]
            accuracy(correct[a] - correct[b], top1, se)
        saved = diff["probe_test_accuracy_difference"]
        probes = np.array([[saved[str(i)][t] for t in TARGETS] for i in range(12)])
        np.testing.assert_allclose(probes, scores[a] - scores[b], rtol=0, atol=1e-10)
        np.testing.assert_allclose(diff["ssdc_by_layer"], curves[a] - curves[b], rtol=0, atol=1e-10)
        yield key, imagenet_row(top1, se, diff["ssdc_by_layer"], probes)


def validate(dest=None):
    check_inventory(PETS, 225)
    check_inventory(IMAGENET, 183)
    n = w7.SIZES["segmentation"]
    bootstrap = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=2000).astype(float)
    shared, tables = {}, {}
    overlaps = []
    for model in TOP1_N:
        features = {}
        for axis in ("both", "row", "column"):
            dense = read_run(PETS, model, axis, features)
            imagenet = read_run(IMAGENET, model, axis, features)
            w7.check(dense["checkpoint"] == imagenet["checkpoint"], model, axis, "backbone")
            for suite, entries in (
                ("pets", check_pets(dense, shared, bootstrap)),
                ("imagenet1k", check_imagenet(imagenet)),
            ):
                for name, metrics in entries:
                    table = "contrasts" if name in PAIRS else "scores"
                    label = (
                        {"first": PAIRS[name][0], "second": PAIRS[name][1]}
                        if name in PAIRS
                        else {"condition": name}
                    )
                    tables.setdefault((suite, table), []).append(
                        {"model": model, "axis": axis, **label, **metrics}
                    )
        for tag in w7.SAES:
            rows, cols = features["row", tag], features["column", tag]
            w7.check(rows | cols == features["both", tag], model, tag, "axis union")
            overlaps.append(
                {
                    "model": model,
                    "sae": tag,
                    "row_count": len(rows),
                    "column_count": len(cols),
                    "union_count": len(rows | cols),
                    "shared_count": len(rows & cols),
                    "shared_ids": " ".join(map(str, sorted(rows & cols))),
                }
            )
    if dest is not None:
        tables["pets", "axis_overlap"] = overlaps
        for (suite, name), records in tables.items():
            (dest / suite).mkdir(exist_ok=True, parents=True)
            write_csv(dest / suite / f"{name}.csv", records)
    print("Verified 30 summaries, 378 arrays, 420 conditions and 600 paired contrasts.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tables", type=Path, help="Rebuild CSVs in pets/ and imagenet1k/ under this directory."
    )
    validate(parser.parse_args().tables)
