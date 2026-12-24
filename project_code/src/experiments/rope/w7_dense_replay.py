"""Replay the full 224 px W7 Pets experiment from its saved predictions.

Run directly from the repository root. Only NumPy is required. The image
bootstrap uses the same draw stream for all conditions and paired contrasts.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
BASE = ROOT / "results/runs/w7_dense_ape"
MODELS = ("supervised", "dino", "augreg", "sam", "deit3")
AXES = ("both", "row", "column")
SIZES = {"segmentation": 3669, "box_centre": 3662, "placement": 1000}
SAES = ("top64_5x", "top64_8x", "top96_5x", "top96_8x")
DIRECT = ["intact", "embed_zero", "embed_perm"]
PER = [
    "recon",
    "pos_zero",
    "rand_uniform",
    "recon_err",
    "pos_zero_err",
    "pos_mean_err",
    "pos_resample_samepos_err",
    "pos_resample_diffpos_err",
    *[f"rand_matched_{i}" for i in range(5)],
    "rand_matched_0_err",
]
SUFFIX = [""] + ["_" + s for s in SAES[1:]]
EXPECTED = DIRECT + [name + suffix for suffix in SUFFIX for name in PER]
SCHEMA = {
    "segmentation__rows": (3669,),
    "segmentation__confusion": (3669, 4),
    "box_centre__rows": (3662,),
    "box_centre__prediction": (3662, 2, 2),
    "box_centre__target": (3662, 2),
    "box_centre__guess": (2,),
    "placement__rows": (1000,),
    "placement__target": (1000, 4, 2),
    "placement__prediction": (1000, 4, 2, 2),
    "placement__shift": (),
}


def check(ok, *where):
    if not ok:
        raise ValueError(" ".join(map(str, where)))


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def iou(arr):
    tn, fp, fn, tp = np.asarray(arr, dtype=np.float64).T
    return 50 * (tn / (tn + fp + fn) + tp / (tp + fp + fn))


def replay(z, boot):
    """Keep per-image metrics for paired tests and bootstrap draws for pixel-pooled mIoU."""
    counts = z["segmentation__confusion"]
    out = {"segmentation": {"miou": (iou(counts.sum(axis=0)), iou(boot @ counts.astype(float)))}}
    for task in ["placement", "box_centre"]:
        pred, target = (z[task + "__" + k] for k in ["prediction", "target"])
        residual = pred - target[..., None, :]
        vals = {}
        for r, read in enumerate(["pooled", "prefix"]):
            for a, axis in enumerate(["y", "x"]):
                key = read + "_" + axis
                if task == "box_centre":
                    vals["error_" + key] = 100 * np.abs(residual[:, r, a])
                    vals["gain_" + key] = 100 * (
                        abs(target[:, a] - z["box_centre__guess"][a]) - abs(residual[:, r, a])
                    )
                    continue
                left = pred[:, 2 * a, r]
                right = pred[:, 2 * a + 1, r]
                mid = target[:, 2 * a : 2 * a + 2, a].mean(1)
                delta = 100 * (right - left) / float(z["placement__shift"])
                vals["tracking_" + key] = delta[:, a]
                vals["leak_" + key] = delta[:, 1 - a]
                vals["direction_" + key] = 50 * (1 + np.sign(np.where(abs(delta[:, a]) < 1, 0, delta[:, a])))
                vals["side_" + key] = 25 * (2 + np.sign(mid - left[:, a]) + np.sign(right[:, a] - mid))
                vals["error_" + key] = 100 * abs(residual[:, :, r, a]).mean(1)
        out[task] = vals
    return out


def compare(out, entry, context, other=None):
    """Check a saved estimate or paired difference, including its standard error."""
    check(set(entry) == set(out), context, "tasks")
    errors = []
    for task, values in out.items():
        check(set(values) == set(entry[task]), context, task, "keys")
        for name, raw in values.items():
            ref = entry[task][name]
            if task == "segmentation":
                est, draws = raw
                if other is not None:
                    adj, sim = other[task][name]
                    est -= adj
                    draws = draws - sim
                se = draws.std(ddof=1)
            else:
                values1 = raw if other is None else raw - other[task][name]
                est = values1.mean()
                se = values1.std(ddof=1) / np.sqrt(len(values1))
            observed = ref["estimate" if other is None else "difference"]
            e = max(float(abs(observed - float(est))), float(abs(ref["standard_error"] - float(se))))
            check(
                np.isfinite([observed, ref["standard_error"], est, se]).all() and e < 1e-4,
                context,
                task,
                name,
                observed,
                est,
                ref["standard_error"],
                se,
            )
            errors.append(e)
    return errors


def inventory():
    hashes = {}
    for line in (BASE / "provenance/results.sha256").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        hashes[name] = digest
    files = [*BASE.glob("pets_*_224_*_full.json"), *(BASE / "outputs").glob("pets_*_224_*_full__*.npz")]
    check(
        len(hashes) == 900 and {f.relative_to(BASE).as_posix() for f in files} == set(hashes),
        "results inventory",
    )
    for f in files:
        check(sha(f) == hashes[f.relative_to(BASE).as_posix()], f, "SHA-256")
    return set(hashes)


def validate():
    """Compare on-disk data, per-image outputs, 360 matched controls and intact references."""
    expected_files = inventory()
    n = SIZES["segmentation"]
    boot = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=2000).astype(float)
    labels = {}
    identity = {}
    features = {}
    max_error = 0.0
    n_metrics = 0
    total = 0
    finished = 0
    n_pairs = 0
    files = set()
    for model in MODELS:
        baseline = json.loads(
            (ROOT / "results/runs/oxford_pets/dense_prediction" / (model + ".json")).read_bytes()
        )
        for axis in AXES:
            stem = f"pets_{model}_224_{axis}_full"
            f = BASE / (stem + ".json")
            d = json.loads(f.read_bytes())
            files.add(f.name)
            check(
                (d["model"], d["axis"], d["dataset"], d["run_variant"], d["resolution"], d["head_resolution"])
                == (model, axis, "pets", "full", 224, 224),
                stem,
                "identity",
            )
            check(
                d["head_digest"] == baseline["heads"] and d["checkpoint"] == baseline["checkpoint"],
                stem,
                "head or checkpoint",
            )
            check(not d["skipped_saes"] and set(d["saes"]) == set(SAES), stem, "SAEs")
            check(d["data_counts"] == {"train": 1536, "dev": 192, "test": 3669}, stem, "split")
            p = d["protocol"]
            check(
                not p["pilot_mode"]
                and p["evaluation_image_limit"] is None
                and p["placement_limit"] == 1000
                and p["batch_size"] == p["placement_batch_size"] == 64
                and p["latent_stat_images_requested"] == 200
                and p["latent_stats_use_rpi"]
                and p["latent_stat_seed"] == 20260908,
                stem,
                "protocol",
            )
            for tag, v in d["saes"].items():
                source = v["latent_calibration_source_rows"]
                check(
                    v["latent_calibration_split"] == "train"
                    and v["axis"] == axis
                    and v["latent_calibration_images"] == 200
                    and len(source) == len(set(source)) == 200
                    and min(source) >= 0
                    and max(source) < 1536,
                    stem,
                    tag,
                    "calibration",
                )
                pos = set(v["positional_features"])
                features[model, axis, tag] = pos
                check(
                    pos
                    and len(pos) == len(v["positional_features"]) == len(v["uniform_draw"])
                    and len(v["matched_draws"]) == 5
                    and all(
                        len(set(draw)) == len(draw) == len(pos) and not set(draw) & pos
                        for draw in v["matched_draws"]
                    ),
                    stem,
                    tag,
                    "matched draws",
                )
                if axis == "column":
                    check(
                        features[model, "both", tag] == features[model, "row", tag] | pos,
                        stem,
                        tag,
                        "feature union",
                    )
            conditions = d["conditions"]
            check(d["result_file"] == f.relative_to(ROOT).as_posix(), stem, "result path")
            check(
                set(conditions) == set(EXPECTED) == set(d["output_arrays"])
                and set(d["paired_vs_intact"]) == set(EXPECTED) - {"intact"},
                stem,
                "condition inventory",
            )
            finished += 1
            metrics = {}
            errors = []
            for name in EXPECTED:
                c = conditions[name]
                key = stem + "/" + name
                check("error" not in c and c["images_scored"] == SIZES, key, "counts")
                file = BASE / "outputs" / (stem + "__" + name + ".npz")
                files.add("outputs/" + file.name)
                check(d["output_arrays"][name] == file.relative_to(ROOT).as_posix(), key, "filename")
                with np.load(file, allow_pickle=False) as a:
                    z = {k: a[k] for k in a.files}
                check(set(z) == set(SCHEMA), key, "schema")
                for field, x in z.items():
                    check(x.shape == SCHEMA[field] and np.isfinite(x).all(), key, field, x.shape)
                    if field.endswith(("rows", "target", "guess", "shift")):
                        check(np.array_equal(labels.setdefault(field, x), x), key, "different labels", field)
                if not total:
                    for task, count in SIZES.items():
                        check(len(set(z[task + "__rows"])) == count, key, "duplicate source IDs", task)
                    check(
                        np.isin(z["box_centre__rows"], z["segmentation__rows"]).all()
                        and np.array_equal(z["placement__rows"], z["box_centre__rows"][:1000]),
                        key,
                        "row pairing",
                    )
                    check(abs(float(z["placement__shift"]) - 4 / 14) < 1e-10, key, "displacement")
                    for a in range(2):
                        t = z["placement__target"]
                        check(
                            np.allclose(t[:, 2 * a + 1] - t[:, 2 * a], np.eye(2)[a] * 4 / 14, atol=1e-7),
                            key,
                            "target",
                        )
                counts = z["segmentation__confusion"]
                check(np.min(counts) >= 0 and np.max(counts.sum(1)) <= 224**2, key, "pixel counts")
                pixel_labels = counts.reshape(-1, 2, 2).sum(2)
                check(
                    np.array_equal(labels.setdefault("counts", pixel_labels), pixel_labels),
                    key,
                    "class pixel counts",
                )
                if name in DIRECT or name.startswith("recon"):
                    refname = "intact" if name.startswith("recon_err") else name
                    for field in [
                        "segmentation__confusion",
                        "box_centre__prediction",
                        "placement__prediction",
                    ]:
                        old = identity.setdefault((model, refname, field), z[field])
                        check(np.array_equal(old, z[field]), key, field, "identity or axis mismatch")
                metrics[name] = replay(z, boot)
                errors.extend(compare(metrics[name], c["metrics"], key))
                if name != "intact":
                    errors.extend(
                        compare(
                            metrics["intact"],
                            d["paired_vs_intact"][name]["metrics"],
                            key + " vs intact",
                            metrics[name],
                        )
                    )
                total += 1
            expected_pairs = set()
            for suffix in SUFFIX:
                for i in ["0", "1", "2", "3", "4", "0_err"]:
                    rnd = "rand_matched_" + i + suffix
                    pos = "pos_zero" + ("_err" if i.endswith("_err") else "") + suffix
                    contrast = rnd + "_minus_" + pos
                    expected_pairs.add(contrast)
                    pair = d["primary_pairwise_controls"][contrast]
                    errors.extend(compare(metrics[rnd], pair["metrics"], stem + "/" + contrast, metrics[pos]))
            check(set(d["primary_pairwise_controls"]) == expected_pairs, stem, "controls")
            n_pairs += len(expected_pairs)
            intact = conditions["intact"]["metrics"]
            deltas = {
                k: float(intact[t][k]["estimate"] - baseline["results"]["intact"][t][k][0])
                for t, k in [("segmentation", "miou")]
                + [("placement", f"tracking_{r}_{a}") for r in ["pooled", "prefix"] for a in ["y", "x"]]
            }
            max_error = max(max_error, max(errors))
            n_metrics += len(errors)
            print(
                f"{stem}: {len(errors)} metrics, max replay error {max(errors):.3g}, "
                f"max intact difference {max(map(abs, deltas.values())):.5f} points"
            )
    check(files == expected_files, "unexpected or missing data")
    check((finished, total, n_pairs) == (15, 885, 360), "suite totals")
    print(
        f"Verified {finished} runs, {total} conditions, {n_pairs} matched contrasts "
        f"and {n_metrics} metric/SE pairs. Largest replay error {max_error:.3g}."
    )


if __name__ == "__main__":
    validate()
