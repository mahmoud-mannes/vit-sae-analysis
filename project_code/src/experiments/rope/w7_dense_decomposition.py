"""W7 dense prediction with SAE-error and patch-embedding decompositions."""
from contextlib import contextmanager, nullcontext
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from experiments.rope import w7_dense_ape as dense
from experiments.rope import w7_decomposition_core as core

w7 = dense.w7

DESCRIPTIONS = {
    "intact": "Original pretrained model.",
    "embed_zero": "Zero patch positional embeddings; preserve prefix tokens.",
    "embed_perm": "Permute effective patch positional embeddings with a fixed seed.",
    "embed_mean": "Replace every patch positional embedding by their mean.",
    "embed_centered": "Subtract the mean patch positional embedding.",
    "embed_zero_pos_zero": "Zero input patch PE, then zero the selected block-2 SAE latents and decode without restoring error.",
    "embed_zero_pos_zero_err": "Zero input patch PE, then zero the selected block-2 SAE latents and restore error from the same no-PE activation.",
    "patch_error_perm": "Restore the full SAE error with patches shuffled within each image.",
    "patch_none": "Zero positional SAE latents; restore prefix error only.",
    "patch_global": "Restore the training global mean patch error.",
    "patch_image": "Restore the current image's mean patch error.",
    "patch_other_image": "Restore a different source image's mean patch error.",
    "patch_position": "Restore the training mean error at each patch position.",
    "patch_position_perm": "Restore the training position mean at permuted slots.",
    "patch_image_position": "Restore the current image mean plus centered training position mean.",
}
CONTRASTS = [
    ("embed_zero_pos_zero_err", "embed_zero_pos_zero"),
    ("pos_zero_err", "embed_zero_pos_zero_err"),
    ("pos_zero", "embed_zero_pos_zero"),
    ("patch_global", "patch_none"),
    ("patch_image", "patch_global"),
    ("patch_image", "patch_other_image"),
    ("patch_position", "patch_global"),
    ("patch_position", "patch_position_perm"),
    ("patch_image_position", "patch_image"),
    ("pos_zero_err", "patch_image_position"),
    ("pos_zero_err", "patch_error_perm"),
    ("patch_error_perm", "patch_none"),
]


def _safe_batch(n, requested):
    if n < 2:
        raise ValueError("donor controls require at least two evaluation images")
    size = min(n, max(2, int(requested)))
    while size > 2 and n % size == 1:
        size -= 1
    return n if n % size == 1 else size


@torch.no_grad()
def _estimate_means(backbone, data, dataset, sae, count, batch_size):
    images, rows = dense._calibration_images(data, dataset, count, w7.TORCH_SEED)
    means = core.ErrorMeans()

    def capture(_module, inputs):
        x = inputs[0][:, backbone.n_prefix:]
        z = sae._apply_sparsity(sae.preactivation(x))
        means.update(x - sae.decode(z))

    handle = backbone.blocks[w7.SAE_LAYER].register_forward_pre_hook(capture)
    try:
        for start in range(0, len(images), batch_size):
            backbone.features(backbone.normalise(images[start:start + batch_size]))
    finally:
        handle.remove()
    if means.n != len(images):
        raise RuntimeError(f"expected {len(images)} calibration images, captured {means.n}")
    return means.finish(), rows.tolist()


def _matched(pos, union, fire, mass):
    # Restrict the W7 candidate pool before drawing, including the opposite axis.
    allowed = [i for i in range(len(fire)) if i not in union]
    if len(allowed) < len(pos):
        raise ValueError("not enough non-positional latents for matched controls")
    ids = list(pos) + allowed
    draws = w7.matched_draws(list(range(len(pos))), fire[ids], mass[ids])
    return [[ids[i] for i in draw] for draw in draws]


def _arms(backbone, sae, pos, stats, draws, means, seed):
    block = backbone.blocks[w7.SAE_LAYER]
    mean_z = stats[1].to(backbone.device)
    uniform = torch.randperm(sae.d_hidden, generator=torch.Generator().manual_seed(0))[:len(pos)].tolist()

    def legacy(mode, features=None, err=False):
        def factory(group):
            return lambda _model: w7.SAEEdit(
                backbone.model, backbone.source, sae, mode, features, err, mean_z,
                backbone.n_prefix, seed=0, samepos_group_size=group,
            )
        return factory(1), factory(4)

    arms = {
        "recon": legacy("recon"),
        "recon_err": legacy("recon", err=True),
        "pos_zero": legacy("zero", pos),
        "pos_zero_err": legacy("zero", pos, True),
        "rand_uniform": legacy("zero", uniform),
        "pos_mean_err": legacy("mean", pos, True),
        "pos_resample_samepos_err": legacy("samepos", pos, True),
        "pos_resample_diffpos_err": legacy("diffpos", pos, True),
    }
    def without_pe(edit_factory):
        @contextmanager
        def context(model):
            with core.patch_pe(model, backbone.source, backbone.n_prefix, "zero"):
                with edit_factory(model):
                    yield
        return context

    for name, preserve in (("embed_zero_pos_zero", False), ("embed_zero_pos_zero_err", True)):
        natural, placement = legacy("zero", pos, preserve)
        arms[name] = (without_pe(natural), without_pe(placement))

    for i, draw in enumerate(draws):
        arms[f"rand_matched_{i}"] = legacy("zero", draw)
    arms["rand_matched_0_err"] = legacy("zero", draws[0], True)

    def decomposed(mode, group):
        return lambda _model: core.DecomposedEdit(
            block, sae, torch.as_tensor(pos, device=backbone.device, dtype=torch.long),
            backbone.n_prefix, means, mode, group, seed,
        )

    for mode in ("none", "global", "image", "other_image", "position", "position_perm", "image_position", "error_perm"):
        arms[f"patch_{mode}"] = (decomposed(mode, 1), decomposed(mode, 4))
    return arms, uniform


def _write(path, result):
    tmp = path.with_suffix(".json.part")
    tmp.write_text(json.dumps(dense._jsonable(result), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def run_model(model, dataset="pets", resolution=224, axis="both", sae_configs=None,
              data_root=None, output_dir=None, batch_size=None, placement_limit=None,
              pilot=False, pilot_images=1000, latent_stat_images=200,
              decomposition_images=1000, seed=0, conditions=None):
    """Run dense W7 decomposition. Calibration uses only the dataset training split."""
    key = str(model).strip().lower()
    if key not in w7.MODELS:
        raise ValueError(f"unknown model {model!r}; choose from {tuple(w7.MODELS)}")
    dataset = dense._dataset_key(dataset)
    dataset = "ade20k" if dataset == "ade" else dataset
    axis = str(axis).lower()
    resolution = int(resolution)
    if axis not in ("both", "row", "column") or resolution not in (224, 320, 448):
        raise ValueError("axis must be both/row/column and resolution 224/320/448")
    if min(int(latent_stat_images), int(decomposition_images)) < 1 or (pilot and int(pilot_images) < 1):
        raise ValueError("calibration and pilot image counts must be positive")
    if placement_limit is not None and int(placement_limit) < 2:
        raise ValueError("placement_limit must be at least 2")
    limit = int(pilot_images) if pilot else None
    placement = min(int(placement_limit or limit), limit) if pilot else placement_limit
    if dataset == "pets" and placement is not None and placement < 2:
        raise ValueError("placement evaluation needs at least two source images")
    if isinstance(conditions, str):
        raise TypeError("conditions must be a sequence of names, not a string")
    selected = None if conditions is None else set(conditions)
    if selected is not None:
        selected.add("intact")
        if selected & {"embed_zero_pos_zero", "embed_zero_pos_zero_err"}:
            selected.add("embed_zero")
        if selected & {"embed_mean", "embed_centered"}:
            selected.add("embed_zero")
    configs = [tuple(map(int, c)) for c in (w7.SAE_CONFIGS if sae_configs is None else sae_configs)]
    if not configs or len(set(configs)) != len(configs):
        raise ValueError("sae_configs must be nonempty and unique")

    data = dense._load_data(dataset, resolution, data_root)
    backbone = dense.dense_backbones.load_backbone(key, size=resolution)
    checkpoint = w7.MODELS[key]["name"]
    if checkpoint != dense.dense_backbones.MODELS[key][0]:
        raise RuntimeError("W7 and dense backbone checkpoints differ")
    head, head_size, head_path = dense._head(key, dataset, resolution)
    requested_batch = max(1, 64 * 224**2 // resolution**2) if batch_size is None else int(batch_size)
    if int(requested_batch) < 1:
        raise ValueError("batch_size must be positive")
    n = len(data.rows("test", limit)) if dataset == "pets" else len(data.images["val"][:limit])
    batch_size = _safe_batch(n, requested_batch)
    placement_batch = dense._balanced_placement_batch(data, placement, batch_size) if dataset == "pets" else None
    root = Path(output_dir or os.environ.get("W7_DECOMPOSITION_OUTPUT") or
                (dense._SRC.parents[1] / "results" / "runs" / dense._DATASETS[dataset] / "dense_prediction" / "w7_decomposition"))
    root.mkdir(parents=True, exist_ok=True)
    # Distinguish changes to protocol as well as model, axis and dataset.
    protocol = dict(pilot=bool(pilot), pilot_images=limit, evaluation_limit=limit,
                    placement_limit=placement, batch_size=batch_size, placement_batch_size=placement_batch,
                    latent_stat_images=int(latent_stat_images), decomposition_images=int(decomposition_images),
                    calibration_seed=w7.TORCH_SEED, permutation_seed=int(seed),
                    requested_conditions=sorted(selected) if selected is not None else None,
                    calibration_split="train", evaluation_split="test" if dataset == "pets" else "val",
                    prefix_policy="Patch decomposition arms restore original prefix error; pos_zero does not.",
                    position_permutation="Fixed across images, applied to centered training position means.",
                    error_permutation="Fixed seeded patch permutation shared across images; prefix error unchanged.",
                    no_pe_sae="Selected features from the intact model; SAE error computed on the same no-PE block-2 activation.",
                    donor_policy="Previous source in batch; placement rotates complete four-view groups.")
    signature = hashlib.sha256(json.dumps([protocol, configs], sort_keys=True).encode()).hexdigest()[:10]
    variant = f"pilot_{limit}" if pilot else "full"
    stem = f"{dataset}_{key}_{resolution}_{axis}_{variant}_{signature}"
    path = root / f"{stem}.json"
    result = dict(experiment="w7_dense_decomposition", model=key, checkpoint=checkpoint,
                  dataset=dataset, resolution=resolution, axis=axis,
                  head_resolution=head_size, head_path=str(head_path),
                  head_digest=(hashlib.sha256(b"".join(np.ascontiguousarray(v).tobytes()
                      for v in (head.w, head.b))).hexdigest()[:16]
                      if dataset == "ade20k" else head.digest()), sae_configs=configs,
                  protocol=protocol, saes={}, conditions={}, paired_vs_intact={},
                  primary_pairwise_controls={}, output_arrays={}, result_file=str(path))
    started = time.perf_counter()
    cache = {}
    index = 0
    direct_names = ["intact", "embed_zero", "embed_perm", "embed_mean", "embed_centered"]
    sae_names = {"embed_zero_pos_zero", "embed_zero_pos_zero_err", "recon", "recon_err", "pos_zero", "pos_zero_err", "rand_uniform",
                 "pos_mean_err", "pos_resample_samepos_err", "pos_resample_diffpos_err",
                 "rand_matched_0_err"} | {f"rand_matched_{i}" for i in range(5)} | {
        f"patch_{mode}" for mode in ("none", "global", "image", "other_image", "position", "position_perm", "image_position", "error_perm")
    }
    if selected is not None and selected - set(direct_names) - sae_names:
        raise ValueError(f"unknown conditions: {sorted(selected - set(direct_names) - sae_names)}")
    total = (len(direct_names) + len(sae_names) * len(configs) if selected is None else
             len(selected.intersection(direct_names)) + len(selected.intersection(sae_names)) * len(configs))

    def score(name, factories, description):
        nonlocal index
        index += 1
        t = time.perf_counter()
        print(f"[{index}/{total}] Running condition: {name}", flush=True)
        try:
            metrics, outputs = dense._score_condition(
                backbone, data, dataset, head, *factories, batch_size, placement_batch, limit, placement)
            result["conditions"][name] = dict(
                description=description, metrics=dense._metric_records(metrics, dataset),
                images_scored={task: len(out["rows"]) for task, out in outputs.items()},
                runtime_seconds=round(time.perf_counter() - t, 2))
            if name != "intact":
                compare("intact", name, outputs, "paired_vs_intact", first_outputs=cache["intact"])
            result["output_arrays"][name] = str(dense._save_condition(root, stem, name, outputs))
            # Keep only reference arms needed for later paired comparisons.
            if name == "intact" or name.split("__")[0] in {
                "patch_none", "patch_global", "patch_image", "patch_position", "patch_position_perm",
                "patch_image_position", "patch_error_perm", "pos_zero", "pos_zero_err", "embed_zero",
                "embed_zero_pos_zero", "embed_zero_pos_zero_err"
            }:
                cache[name] = outputs
            base, sep, tag = name.partition("__")
            pairs = CONTRASTS + [("pos_zero_err", "pos_zero"), ("rand_matched_0_err", "pos_zero_err")]
            for first, second in pairs:
                a, b = first + sep + tag, second + sep + tag
                if name in (a, b) and a in cache and b in cache:
                    compare(a, b, cache[b], "primary_pairwise_controls", first_outputs=cache[a])
            if name.split("__")[0] in {"embed_zero_pos_zero", "embed_zero_pos_zero_err"} and "embed_zero" in cache:
                compare(name, "embed_zero", cache["embed_zero"], "primary_pairwise_controls", first_outputs=outputs)
            if name == "embed_mean" or name == "embed_centered":
                compare(name, "embed_zero", cache["embed_zero"], "primary_pairwise_controls", first_outputs=outputs)
            _write(path, result)
        except Exception as exc:
            result["failure"] = dict(condition=name, error=repr(exc))
            _write(path, result)
            print(f"Condition failed: {name} ({exc!r})", flush=True)
            raise
        print(f"[{index}/{total}] Finished condition: {name} in {time.perf_counter()-t:.1f}s", flush=True)

    def compare(first, second, second_outputs, section, first_outputs):
        values = {task: dense._paired(dataset, task, first_outputs[task], second_outputs[task], head)
                  for task in first_outputs}
        result[section][f"{first}_minus_{second}"] = dict(
            contrast=f"{first} minus {second}", metrics=dense._difference_records(values, dataset))

    direct = direct_names
    print(f"W7 decomposition: {key}, {dataset}, {resolution}px, axis={axis}, {len(configs)} SAE configs", flush=True)
    for name in direct:
        if selected is not None and name not in selected:
            continue
        if name == "intact":
            factory = lambda _model: nullcontext()
        else:
            mode = name.removeprefix("embed_")
            factory = lambda _model, mode=mode: core.patch_pe(backbone.model, backbone.source, backbone.n_prefix, mode, seed)
        score(name, (factory, factory), DESCRIPTIONS[name])
    for k, expansion in configs:
        tag = w7.sae_tag(k, expansion)
        print(f"Calibrating SAE {tag} on training images", flush=True)
        sae, pos, ckpt, sel = w7.load_sae_and_features(w7.MODELS[key]["seed"], k, expansion,
                                                        device=backbone.device, axis=axis)
        union = set(w7.load_top_features(str(sel), "APE", w7.SAE_LAYER, axis="both"))
        stats, stat_rows = dense._dense_latent_stats(backbone, data, dataset, sae, backbone.n_prefix,
                                                     int(latent_stat_images), batch_size)
        draws = _matched(pos, union, stats[0], stats[2])
        means, mean_rows = _estimate_means(backbone, data, dataset, sae, int(decomposition_images), batch_size)
        arms, uniform = _arms(backbone, sae, pos, stats, draws, means, seed)
        result["saes"][tag] = dict(k=k, expansion=expansion, checkpoint=str(ckpt), selectivity=str(sel),
                                   positional_features=pos, uniform_features=uniform, matched_features=draws,
                                   latent_stat_rows=stat_rows, decomposition_rows=mean_rows,
                                   decomposition_count=len(mean_rows))
        for name, factories in arms.items():
            if selected is not None and name not in selected:
                continue
            score(f"{name}__{tag}", factories, DESCRIPTIONS.get(name, dense._condition_description(name, axis)))
        cache = {name: value for name, value in cache.items() if "__" not in name}
        del arms, factories, sae, means, stats
    result["runtime_seconds"] = round(time.perf_counter() - started, 2)
    _write(path, result)
    print(f"Saved W7 decomposition results to {path}", flush=True)
    return result


def run_models(models=None, **kwargs):
    return {model: run_model(model, **kwargs) for model in (models or tuple(w7.MODELS))}
