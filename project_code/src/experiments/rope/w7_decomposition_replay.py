"""Verify the saved W7 Pets decomposition and rebuild its two tables using NumPy."""

import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import w7_dense_replay as w7
    from .w7_dense_tables import row, write_csv
else:
    import w7_dense_replay as w7
    from w7_dense_tables import row, write_csv

RESULTS = w7.ROOT / "results/runs/oxford_pets/dense_prediction/w7_decomposition"
MODELS = ("supervised", "deit3", "dino", "sam", "augreg")
DIRECT = [*w7.DIRECT, "embed_mean", "embed_centered"]
PATCH = (
    "none",
    "global",
    "image",
    "other_image",
    "position",
    "position_perm",
    "image_position",
    "error_perm",
)
PER_SAE = [*w7.PER, "embed_zero_pos_zero", "embed_zero_pos_zero_err", *("patch_" + p for p in PATCH)]
EXPECTED = set(DIRECT) | {f"{arm}__{tag}" for tag in w7.SAES for arm in PER_SAE}
EXTRA = {
    f"{left}__{tag}_minus_{right}__{tag}"
    for tag in w7.SAES
    for left, right in (("patch_image", "patch_other_image"), ("rand_matched_0_err", "pos_zero_err"))
}


def check_inventory():
    hashes = {}
    for line in (RESULTS / "results.sha256").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        hashes[name] = digest
    files = [*RESULTS.glob("*.json"), *(RESULTS / "outputs").glob("*.npz")]
    names = {p.relative_to(RESULTS).as_posix() for p in files}
    w7.check(len(names) == 511 and names == set(hashes), "unexpected result inventory")
    for path in files:
        w7.check(w7.sha(path) == hashes[path.relative_to(RESULTS).as_posix()], path, "SHA-256")


def check_protocol(run, model, source):
    w7.check(
        run["experiment"] == "w7_dense_decomposition"
        and run["model"] == model
        and run["dataset"] == "pets"
        and run["axis"] == "both"
        and run["resolution"] == run["head_resolution"] == 224
        and "failure" not in run,
        model,
        "run",
    )
    p = run["protocol"]
    w7.check(
        p["pilot"] is False
        and p["requested_conditions"] is None
        and p["evaluation_limit"] is None
        and p["placement_limit"] is None
        and p["calibration_split"] == "train"
        and p["evaluation_split"] == "test"
        and p["latent_stat_images"] == 200
        and p["decomposition_images"] == 1000
        and p["batch_size"] == p["placement_batch_size"] == 64
        and p["calibration_seed"] == 20260908
        and p["permutation_seed"] == 0,
        model,
        "protocol",
    )
    w7.check(run["result_file"] == source.relative_to(w7.ROOT).as_posix(), model, "result path")
    w7.check(set(run["conditions"]) == set(run["output_arrays"]) == EXPECTED, model, "conditions")
    w7.check(set(run["saes"]) == set(w7.SAES), model, "SAEs")
    order = np.random.default_rng(p["calibration_seed"]).permutation(1536)
    for tag, sae in run["saes"].items():
        w7.check(
            tag == f"top{sae['k']}_{sae['expansion']}x"
            and sae["decomposition_count"] == 1000
            and np.array_equal(sae["decomposition_rows"], order[:1000])
            and np.array_equal(sae["latent_stat_rows"], order[:200]),
            model,
            tag,
            "calibration",
        )
        pos = set(sae["positional_features"])
        w7.check(
            pos and len(pos) == len(sae["positional_features"]) and len(sae["matched_features"]) == 5,
            model,
            tag,
            "feature counts",
        )
        for draw in sae["matched_features"]:
            w7.check(
                len(set(draw)) == len(draw) == len(pos)
                and not pos.intersection(draw)
                and min(draw) >= 0
                and max(draw) < 768 * sae["expansion"],
                model,
                tag,
                "matched features",
            )


def load_condition(path, shared, bootstrap):
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    w7.check(set(arrays) == set(w7.SCHEMA), path, "schema")
    for field, values in arrays.items():
        w7.check(values.shape == w7.SCHEMA[field] and np.isfinite(values).all(), path, field)
        if field.endswith(("rows", "target", "guess", "shift")):
            w7.check(np.array_equal(shared.setdefault(field, values), values), path, "unpaired", field)
    counts = arrays["segmentation__confusion"]
    pixels = counts.reshape(-1, 2, 2).sum(2)
    w7.check(
        counts.min() >= 0
        and counts.sum(1).max() <= 224**2
        and np.array_equal(shared.setdefault("pixels", pixels), pixels),
        path,
        "pixel counts",
    )
    boxes = arrays["box_centre__rows"]
    w7.check(
        np.array_equal(arrays["segmentation__rows"], np.arange(1728, 5397))
        and np.all(np.diff(boxes) > 0)
        and np.isin(boxes, arrays["segmentation__rows"]).all()
        and np.array_equal(arrays["placement__rows"], boxes[:1000]),
        path,
        "test rows",
    )
    target = arrays["placement__target"]
    w7.check(
        np.allclose(target[:, 1::2] - target[:, ::2], np.eye(2) * 4 / 14, atol=1e-7)
        and abs(float(arrays["placement__shift"]) - 4 / 14) < 1e-10,
        path,
        "placement moves",
    )
    return w7.replay(arrays, bootstrap)


def validate(dest):
    check_inventory()
    extra = json.loads((RESULTS / "supplemental_pairs.json").read_bytes())["models"]
    w7.check(set(extra) == set(MODELS), "supplement models")
    n = w7.SIZES["segmentation"]
    bootstrap = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=2000).astype(float)
    shared, scores, pairs, errors = {}, [], [], []
    for model in MODELS:
        (source,) = RESULTS.glob(f"pets_{model}_224_both_full_*.json")
        run = json.loads(source.read_bytes())
        check_protocol(run, model, source)
        data = {}
        for name, record in run["conditions"].items():
            path = RESULTS / "outputs" / f"{source.stem}__{name}.npz"
            w7.check(run["output_arrays"][name] == path.relative_to(w7.ROOT).as_posix(), name, "path")
            w7.check(record["images_scored"] == w7.SIZES, name, "counts")
            data[name] = load_condition(path, shared, bootstrap)
            errors.extend(w7.compare(data[name], record["metrics"], name))
            scores.append({"model": model, "condition": name, **row(record["metrics"])})

        baseline, primary = run["paired_vs_intact"], run["primary_pairwise_controls"]
        w7.check(set(baseline) == {"intact_minus_" + arm for arm in EXPECTED - {"intact"}}, model, "intact")
        w7.check(
            len(primary) == 58 and not EXTRA.intersection(primary) and set(extra[model]) == EXTRA,
            model,
            "contrast inventory",
        )
        for kind, records in (("intact", baseline), ("runner", primary), ("supplement", extra[model])):
            for key, record in records.items():
                a, b = key.split("_minus_")
                w7.check(record["contrast"] == f"{a} minus {b}", key, "orientation")
                errors.extend(w7.compare(data[a], record["metrics"], key, data[b]))
                if kind != "intact":
                    pairs.append(
                        {
                            "model": model,
                            "source": kind,
                            "first": a,
                            "second": b,
                            **row(record["metrics"], field="difference"),
                        }
                    )
        print(f"Verified {model}", flush=True)
    w7.check(len(scores) == 505 and len(pairs) == 330 and len(errors) == 38715, "incomplete replay")
    print(f"Checked {len(errors)} estimates or differences with SEs. Largest discrepancy {max(errors):.3g}.")
    if dest is not None:
        dest.mkdir(parents=True, exist_ok=True)
        write_csv(dest / "scores.csv", scores)
        write_csv(dest / "contrasts.csv", pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tables", type=Path, help="Optionally regenerate scores.csv and contrasts.csv here."
    )
    validate(parser.parse_args().tables)
