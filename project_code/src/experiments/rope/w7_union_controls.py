"""Rescore only overlapping single-axis matched controls from the W7 Pets run.

Use the original environment, weights, and SAE set. No original files are
modified. A completed condition is resumable after its digest is recorded.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

if __package__:
    from .w7_dense_replay import BASE, MODELS, SAES, SIZES, SUFFIX, check, sha
else:
    from w7_dense_replay import BASE, MODELS, SAES, SIZES, SUFFIX, check, sha

OUT = BASE.parent / "w7_dense_ape_union_controls"
AXES = ("row", "column")
SELECTION = "exclude_row_column_union"


def sources(model):
    """Check the three original summaries before choosing any draws."""
    paths = {a: BASE / f"pets_{model}_224_{a}_full.json" for a in (*AXES, "both")}
    sums = {
        name: digest
        for digest, name in (
            s.split(maxsplit=1) for s in (BASE / "provenance/results.sha256").read_text().splitlines()
        )
    }
    for path in paths.values():
        check(sha(path) == sums[path.name], path.name, "source digest")
    return {a: json.loads(path.read_bytes()) for a, path in paths.items()}


def select_draws(match, targets, union, fire, mass, previous):
    """Reproduce the source draws, then replace only draws touching either axis.

    W7 excludes the matching targets from its candidate array. Give it the
    targets followed by every allowed latent in original dictionary order.
    This preserves target order and uses the W7 normalization on the restricted
    candidate pool. Translate the sampled indices back to original SAE IDs.
    """
    check(len(targets) == len(set(targets)) and set(targets) <= union, "invalid targets")
    check(len(previous) == 5 and len(fire) == len(mass), "bad source inputs")
    check(match(targets, fire, mass) == previous, "could not replay original W7 draws")
    eligible = [i for i in range(len(fire)) if i not in union]
    check(len(eligible) >= len(targets), "insufficient eligible latents")
    ids = list(targets) + eligible
    proposed = match(list(range(len(targets))), fire[ids], mass[ids])
    chosen = []
    for i, original in enumerate(previous):
        if set(original) & union:
            new = [ids[j] for j in proposed[i]]
        else:
            new = original
        check(len(set(new)) == len(new) == len(targets) and not union.intersection(new), "invalid draw", i)
        chosen.append(new)
    return chosen


def affected(draws, union, suffix):
    """Draw 0 supplies both its plain and error-preserving conditions."""
    for i, original in enumerate(draws):
        if union.intersection(original):
            yield f"rand_matched_{i}{suffix}", i, False
            if i == 0:
                yield f"rand_matched_0_err{suffix}", i, True


def save_json(path, obj):
    tmp = path.with_suffix(".json.part")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def score(dense, backbone, data, head, sae, ids, preserve):
    def edit(model):
        return dense.w7.SAEEdit(
            model, backbone.source, sae, "zero", feats=ids, err=preserve, npt=backbone.n_prefix
        )

    return dense._score_condition(
        backbone,
        data,
        "pets",
        head,
        edit,
        edit,
        batch_size=64,
        placement_batch_size=64,
        evaluation_limit=None,
        placement_limit=None,
    )


def run_model(model, out):
    import torch
    from experiments.rope import w7_dense_ape as dense

    w7 = dense.w7
    source = sources(model)
    data = dense._load_data("pets", 224, None)
    backbone = dense.dense_backbones.load_backbone(model, size=224)
    head, _, _ = dense._head(model, "pets", 224)
    check(torch.cuda.is_available() and backbone.device.type == "cuda", "CUDA required")
    check(dense._balanced_placement_batch(data, None, 64) == 64, "placement batch size changed")
    results = {}
    for axis in AXES:
        ref = source[axis]
        check(head.digest() == ref["head_digest"], model, "changed frozen heads")
        check(torch.__version__ == ref["environment"]["torch"], "PyTorch version changed")
        stem = f"pets_{model}_224_{axis}_union"
        file = out / (stem + ".json")
        meta = {
            "experiment": "w7_dense_ape_union_controls",
            "selection": SELECTION,
            "model": model,
            "axis": axis,
            "source": ref["result_file"],
            "source_sha256": sha(BASE / Path(ref["result_file"]).name),
            "head_digest": head.digest(),
            "environment": {"torch": str(torch.__version__), "gpu": torch.cuda.get_device_name()},
        }
        result = json.loads(file.read_bytes()) if file.exists() else {**meta, "saes": {}, "conditions": {}}
        check(all(result[k] == v for k, v in meta.items()), stem, "different run in destination")
        results[axis] = result

    for tag, suffix in zip(SAES, SUFFIX):
        spec = source["both"]["saes"][tag]
        k, expansion = spec["k"], spec["expansion"]
        sae, all_ids, _, _ = w7.load_sae_and_features(
            w7.MODELS[model]["seed"], k, expansion, device=backbone.device, axis="both"
        )
        union = set(all_ids)
        check(
            union
            == set(spec["positional_features"])
            == set().union(*(source[a]["saes"][tag]["positional_features"] for a in AXES)),
            model,
            tag,
            "union",
        )
        stats, rows = dense._dense_latent_stats(backbone, data, "pets", sae, backbone.n_prefix, 200, 64)
        fire, _, mass = stats
        stats_file = out / "matching" / f"{model}_{tag}.npz"
        if stats_file.exists():
            with np.load(stats_file, allow_pickle=False) as old:
                check(
                    np.array_equal(fire.numpy(), old["fire"]) and np.array_equal(mass.numpy(), old["mass"]),
                    model,
                    tag,
                    "matching statistics changed",
                )
        else:
            tmp = stats_file.with_suffix(".part")
            with tmp.open("wb") as f:
                np.savez_compressed(f, fire=fire.numpy(), mass=mass.numpy(), rows=rows)
            tmp.replace(stats_file)

        for axis in AXES:
            stem = f"pets_{model}_224_{axis}_union"
            file = out / (stem + ".json")
            original = source[axis]["saes"][tag]
            check(rows == original["latent_calibration_source_rows"], stem, tag, "calibration rows")
            targets = original["positional_features"]
            prior = original["matched_draws"]
            chosen = select_draws(w7.matched_draws, targets, union, fire, mass, prior)
            info = {
                "positional_features": targets,
                "excluded_union": sorted(union),
                "matched_draws": chosen,
                "replaced_indices": [i for i, draw in enumerate(prior) if union.intersection(draw)],
                "matching_stats": "matching/" + stats_file.name,
                "matching_sha256": sha(stats_file),
            }
            result = results[axis]
            check(result["saes"].setdefault(tag, info) == info, stem, tag, "inconsistent plan")
            for name, index, preserve in affected(prior, union, suffix):
                artifact = out / "outputs" / f"{stem}__{name}.npz"
                if name in result["conditions"]:
                    check(sha(artifact) == result["conditions"][name]["sha256"], artifact, "digest")
                    continue
                started = time.monotonic()
                print(f"{stem} {name} starting", flush=True)
                metrics, outputs = score(dense, backbone, data, head, sae, chosen[index], preserve)
                counts = {task: len(values["rows"]) for task, values in outputs.items()}
                check(counts == SIZES, stem, name, counts)
                saved = dense._save_condition(out, stem, name, outputs)
                check(saved == artifact, "unexpected output path")
                result["conditions"][name] = {
                    "sae": tag,
                    "draw": index,
                    "error_preserved": preserve,
                    "images_scored": counts,
                    "metrics": dense._metric_records(metrics, "pets"),
                    "file": "outputs/" + artifact.name,
                    "sha256": sha(artifact),
                }
                save_json(file, result)
                print(f"{stem} {name} saved in {time.monotonic() - started:.1f}s", flush=True)
        del sae
    count = sum(len(r["conditions"]) for r in results.values())
    print(f"Completed {model}: {count} conditions", flush=True)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, required=True, help="separate directory for corrected controls"
    )
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    out = args.output.resolve()
    check(not out.is_relative_to(BASE.resolve()), "use a separate directory from the original results")
    for sub in ("outputs", "matching"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    count = sum(run_model(model, out) for model in args.models)
    if tuple(args.models) == tuple(MODELS):
        check(count == 233, "expected 233 replacements", count)
    print(f"Completed {count} corrected conditions.", flush=True)


if __name__ == "__main__":
    main()
