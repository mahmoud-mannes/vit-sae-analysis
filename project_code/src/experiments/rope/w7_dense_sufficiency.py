"""W7 dense sufficiency: transfer intact selected SAE contributions into a no-PE run.

    from experiments.rope.w7_dense_sufficiency import run_model
    run_model("supervised", axis="both", pilot=True, pilot_images=500)
"""
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

from experiments.rope import w7_dense_ape as dense
from experiments.rope import w7_dense_decomposition as decomposition
from experiments.rope import w7_decomposition_core as core
from experiments.rope.w7_sufficiency_core import paired_restore

w7 = dense.w7
DESCRIPTIONS = {
    "intact": "Original model with patch positional embeddings.",
    "embed_zero": "Zero input patch positional embeddings, preserving prefix embeddings.",
    "restore_positional": "With input patch PE zeroed, transfer selected block-2 decoder contributions from the intact run of the same input. Preserve the no-PE residual and prefix tokens.",
    "restore_matched_random": "Transfer matched-random block-2 SAE contributions from the intact run of the same input into the no-PE residual. Preserve prefix tokens.",
    "restore_positional_shuffled": "Transfer intact positional latent targets after shuffling patch slots within each input. Subtract the recipient's selected no-PE contributions at their original slots.",
}
PAIRS = [
    ("restore_positional", "embed_zero"),
    ("restore_matched_random", "embed_zero"),
    ("restore_positional", "restore_matched_random"),
    ("restore_positional", "restore_positional_shuffled"),
    ("intact", "restore_positional"),
]


def _write(path, result):
    tmp = path.with_suffix(".json.part")
    tmp.write_text(json.dumps(dense._jsonable(result), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def run_model(model, dataset="pets", resolution=224, axis="both", sae_configs=None,
              data_root=None, output_dir=None, batch_size=None, placement_limit=None,
              pilot=False, pilot_images=1000, latent_stat_images=200, seed=0, matched_draw=0):
    """Run the five sufficiency conditions with the frozen W7 dense heads."""
    key = str(model).strip().lower()
    if key not in w7.MODELS:
        raise ValueError(f"unknown model {model!r}; choose from {tuple(w7.MODELS)}")
    dataset = dense._dataset_key(dataset)
    dataset = "ade20k" if dataset == "ade" else dataset
    axis, resolution = str(axis).lower(), int(resolution)
    if axis not in ("both", "row", "column") or resolution not in (224, 320, 448):
        raise ValueError("axis must be both/row/column and resolution 224/320/448")
    if int(latent_stat_images) < 1 or (pilot and int(pilot_images) < 2):
        raise ValueError("calibration must be positive and pilot needs at least two images")
    if not 0 <= int(matched_draw) < 5:
        raise ValueError("matched_draw must be 0 through 4")
    if placement_limit is not None and int(placement_limit) < 2:
        raise ValueError("placement_limit must be at least two")
    configs = [tuple(map(int, c)) for c in (w7.SAE_CONFIGS if sae_configs is None else sae_configs)]
    if not configs or len(set(configs)) != len(configs):
        raise ValueError("sae_configs must be nonempty and unique")
    limit = int(pilot_images) if pilot else None
    placement = min(int(placement_limit or limit), limit) if pilot else placement_limit
    data = dense._load_data(dataset, resolution, data_root)
    backbone = dense.dense_backbones.load_backbone(key, size=resolution)
    checkpoint = w7.MODELS[key]["name"]
    if checkpoint != dense.dense_backbones.MODELS[key][0]:
        raise RuntimeError("W7 and dense backbone checkpoints differ")
    head, head_size, head_path = dense._head(key, dataset, resolution)
    requested_batch = max(1, 64 * 224**2 // resolution**2) if batch_size is None else int(batch_size)
    if requested_batch < 1:
        raise ValueError("batch_size must be positive")
    n = len(data.rows("test", limit)) if dataset == "pets" else len(data.images["val"][:limit])
    if n < 1:
        raise ValueError("empty evaluation split")
    batch_size = requested_batch
    placement_batch = dense._balanced_placement_batch(data, placement, batch_size) if dataset == "pets" else None
    root = Path(output_dir or os.environ.get("W7_SUFFICIENCY_OUTPUT") or
                (dense._SRC.parents[1] / "results" / "runs" / dense._DATASETS[dataset] / "dense_prediction" / "w7_sufficiency"))
    root.mkdir(parents=True, exist_ok=True)
    protocol = dict(pilot=bool(pilot), evaluation_limit=limit, placement_limit=placement,
                    batch_size=batch_size, placement_batch_size=placement_batch,
                    latent_stat_images=int(latent_stat_images), calibration_seed=w7.TORCH_SEED,
                    matched_draw=int(matched_draw), permutation_seed=int(seed),
                    restoration="Intact minus no-PE selected latent decoder contributions at block 2.",
                    donor="Same input batch and patch grid, including each placement view.",
                    prefix_policy="Only patch contributions are transferred. Prefix tokens remain from the no-PE run.",
                    shuffle="Fixed patch permutation of intact targets, shared across features and images.",
                    calibration_split="train", evaluation_split="test" if dataset == "pets" else "val")
    signature = hashlib.sha256(json.dumps([protocol, configs], sort_keys=True).encode()).hexdigest()[:10]
    variant = f"pilot_{limit}" if pilot else "full"
    stem = f"{dataset}_{key}_{resolution}_{axis}_{variant}_{signature}"
    path = root / f"{stem}.json"
    result = dict(experiment="w7_dense_sufficiency", model=key, checkpoint=checkpoint,
                  dataset=dataset, resolution=resolution, axis=axis, sae_configs=configs,
                  head_resolution=head_size, head_path=str(head_path),
                  head_digest=(hashlib.sha256(b"".join(np.ascontiguousarray(v).tobytes()
                      for v in (head.w, head.b))).hexdigest()[:16]
                      if dataset == "ade20k" else head.digest()),
                  protocol=protocol, saes={}, conditions={}, primary_pairwise_controls={},
                  output_arrays={}, result_file=str(path))
    cache = {}
    started = time.perf_counter()
    index = 0
    total = 2 + 3 * len(configs)

    def score(name, factory, description, norm=None):
        nonlocal index
        index += 1
        t = time.perf_counter()
        print(f"[{index}/{total}] Running {name}", flush=True)
        try:
            metrics, outputs = dense._score_condition(backbone, data, dataset, head, factory, factory,
                                                       batch_size, placement_batch, limit, placement)
            rec = dict(description=description, metrics=dense._metric_records(metrics, dataset),
                       images_scored={task: len(out["rows"]) for task, out in outputs.items()},
                       runtime_seconds=round(time.perf_counter() - t, 2))
            if norm is not None:
                rec["correction_rms_l2_per_patch"] = (norm["sum_squared"] / norm["patches"]) ** 0.5
                rec["correction_patches_scored"] = norm["patches"]
            result["conditions"][name] = rec
            result["output_arrays"][name] = str(dense._save_condition(root, stem, name, outputs))
            cache[name] = outputs
            for a, b in PAIRS:
                # Baselines are shared across SAE configurations.
                first = a + suffix if a.startswith("restore_") else a
                second = b + suffix if b.startswith("restore_") else b
                if name not in (first, second) or first not in cache or second not in cache:
                    continue
                values = {task: dense._paired(dataset, task, cache[first][task], cache[second][task], head)
                          for task in cache[first]}
                result["primary_pairwise_controls"][f"{first}_minus_{second}"] = dict(
                    contrast=f"{first} minus {second}", metrics=dense._difference_records(values, dataset))
            _write(path, result)
        except Exception as exc:
            print(f"Condition failed: {name} ({exc!r})", flush=True)
            result["failure"] = dict(condition=name, error=repr(exc))
            _write(path, result)
            raise
        print(f"[{index}/{total}] Finished {name} in {time.perf_counter()-t:.1f}s", flush=True)

    from contextlib import nullcontext
    suffix = ""
    score("intact", lambda _model: nullcontext(), DESCRIPTIONS["intact"])
    score("embed_zero", lambda _model: core.patch_pe(backbone.model, backbone.source, backbone.n_prefix, "zero"),
          DESCRIPTIONS["embed_zero"])
    for k, expansion in configs:
        tag = w7.sae_tag(k, expansion)
        suffix = "__" + tag
        sae, pos, ckpt, sel = w7.load_sae_and_features(w7.MODELS[key]["seed"], k, expansion,
                                                     device=backbone.device, axis=axis)
        union = set(w7.load_top_features(str(sel), "APE", w7.SAE_LAYER, axis="both"))
        stats, rows = dense._dense_latent_stats(backbone, data, dataset, sae, backbone.n_prefix,
                                                int(latent_stat_images), batch_size)
        draws = decomposition._matched(pos, union, stats[0], stats[2])
        random = draws[int(matched_draw)]
        result["saes"][tag] = dict(k=k, expansion=expansion, checkpoint=str(ckpt), selectivity=str(sel),
                                   positional_features=pos, matched_random_features=random,
                                   calibration_rows=rows)
        for name, features, shuffled in (
            ("restore_positional", pos, False),
            ("restore_matched_random", random, False),
            ("restore_positional_shuffled", pos, True),
        ):
            norm = dict(sum_squared=0., patches=0)
            factory = lambda _model, f=features, sh=shuffled, norm=norm: paired_restore(
                backbone, sae, f, shuffled=sh, seed=int(seed), norms=norm)
            score(name + suffix, factory, DESCRIPTIONS[name], norm)
        # Only baseline outputs are needed for the next SAE.
        cache = {name: value for name, value in cache.items() if name in ("intact", "embed_zero")}
        del sae, stats, factory
    result["runtime_seconds"] = round(time.perf_counter() - started, 2)
    _write(path, result)
    print(f"Saved W7 sufficiency results to {path}", flush=True)
    return result


def run_models(models=None, **kwargs):
    return {model: run_model(model, **kwargs) for model in (models or tuple(w7.MODELS))}
