"""Run the W7 APE interventions against the repository's frozen dense heads.

Notebook use::

    from experiments.rope.w7_dense_ape import run_model
    result = run_model("sam", dataset="pets", resolution=224)

ADE20K uses the frozen scene heads and therefore reports scene mIoU and pixel
accuracy only. Oxford-IIIT Pet reports segmentation, box-centre, and placement.
No ImageNet readouts are run by this entry point.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

_SRC = Path(__file__).resolve().parents[2]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from dense_prediction import backbones as dense_backbones
from dense_prediction import scenes, suite
from dense_prediction import pets as pet_data
from experiments.rope import w7_controls_ape as w7


_DATASETS = {"pets": "oxford_pets", "ade20k": "ade20k_val", "ade": "ade20k_val"}
_APE_MODELS = tuple(w7.MODELS)


def _dataset_key(dataset):
    key = str(dataset).strip().lower()
    if key not in _DATASETS:
        raise ValueError(f"dataset must be 'pets' or 'ade20k', got {dataset!r}")
    return key


def _load_data(dataset, resolution, data_root):
    if dataset == "pets":
        return pet_data.load(data_root, resolution)
    return scenes.load(data_root, resolution)


def _install_seeded_rpi_hook(model, source, seed):
    """Install W7's batch-shared random patch permutation with a local seed."""
    generator = torch.Generator(device="cpu").manual_seed(int(seed))

    def permute(_module, _inputs, output):
        batch, channels, height, width = output.shape
        order = torch.randperm(height * width, generator=generator).to(output.device)
        return output.flatten(2).index_select(2, order).reshape(batch, channels, height, width)

    return w7.get_patch_embed_conv(model, source).register_forward_hook(permute)


def _head(backbone_name, dataset, resolution):
    """Load an exact-resolution frozen head, falling back to the 224 head.

    The 224 head at 320 px is a valid carried-over readout, but it is labelled
    as such in the result. At 448 px, this checkout has task-specific heads.
    """
    if dataset == "pets":
        head_dir = suite.HEADS
        filename = lambda name, size: f"{name}.npz" if size == pet_data.SIZE else f"{name}_{size}.npz"
        load = suite.load_heads
    else:
        head_dir = scenes.HEADS
        filename = scenes.head_name
        load = scenes.load_head

    exact = head_dir / filename(backbone_name, resolution)
    if exact.is_file():
        chosen_size = resolution
    else:
        fallback = head_dir / filename(backbone_name, pet_data.SIZE)
        if resolution == pet_data.SIZE or not fallback.is_file():
            raise FileNotFoundError(
                f"no frozen {dataset} head for {backbone_name!r} at {resolution}px "
                f"(checked {exact}) and no 224px fallback at {fallback}"
            )
        chosen_size = pet_data.SIZE
    return load(backbone_name, chosen_size), chosen_size, head_dir / filename(backbone_name, chosen_size)


def _calibration_images(data, dataset, count, seed):
    if count < 1:
        raise ValueError("latent_stat_images must be positive")
    if dataset == "pets":
        rows = data.rows("train")
        images = data.images[rows]
    else:
        images = data.images["train"]
    n = min(int(count), len(images))
    order = np.random.default_rng(seed).permutation(len(images))[:n]
    source_rows = rows[order] if dataset == "pets" else order
    return images[order], source_rows


@torch.no_grad()
def _dense_latent_stats(backbone, data, dataset, sae, n_prefix, count, batch_size):
    """W7 firing/mass matching statistics from the dense task's training split."""
    images, row_ids = _calibration_images(data, dataset, count, w7.TORCH_SEED)
    blocks = dense_backbones.get_vit_blocks(backbone.model, backbone.source)
    totals = {"n": 0, "fire": None, "sum": None}

    def capture(_module, inputs):
        x = inputs[0] if isinstance(inputs, tuple) else inputs
        z = sae._apply_sparsity(sae.preactivation(x))[:, n_prefix:, :].reshape(-1, sae.d_hidden).float()
        fire, total = (z > 0).float().sum(0), z.sum(0)
        totals["fire"] = fire if totals["fire"] is None else totals["fire"] + fire
        totals["sum"] = total if totals["sum"] is None else totals["sum"] + total
        totals["n"] += len(z)

    block_handle = blocks[w7.SAE_LAYER].register_forward_pre_hook(capture)
    rpi_handle = _install_seeded_rpi_hook(backbone.model, backbone.source, w7.TORCH_SEED)
    try:
        with torch.inference_mode():
            for start in range(0, len(images), batch_size):
                x = backbone.normalise(images[start : start + batch_size])
                backbone.features(x)
    finally:
        rpi_handle.remove()
        block_handle.remove()

    fire = totals["fire"] / totals["n"]
    meanz = totals["sum"] / totals["n"]
    mass = meanz * sae.W_dec.detach().norm(dim=1)
    return (fire.cpu(), meanz.cpu(), mass.cpu()), row_ids.tolist()


def _balanced_placement_batch(data, limit, batch_size):
    """Choose a placement chunk with >=2 source images even in its final batch."""
    rows = data.rows("test", limit or suite.N_PLACEMENT_TEST, valid_only=True)
    n = len(rows)
    if n < 2:
        raise ValueError("W7 same-position placement control needs at least two valid test images")
    chunk = max(2, int(batch_size) // 4)
    if n > chunk and n % chunk == 1:
        upper = min(n, max(chunk * 2, chunk + 2))
        candidates = sorted(range(2, upper + 1), key=lambda candidate: (abs(candidate - chunk), candidate))
        chunk = next(candidate for candidate in candidates if candidate >= n or n % candidate != 1)
    return 4 * chunk


def _flatten_arrays(value, prefix=""):
    found = {}
    for key, item in value.items():
        name = f"{prefix}__{key}" if prefix else str(key)
        if isinstance(item, dict):
            found.update(_flatten_arrays(item, name))
        elif isinstance(item, np.ndarray):
            found[name] = item
        elif isinstance(item, (list, tuple)) and item and isinstance(item[0], (np.ndarray, np.generic)):
            found[name] = np.asarray(item)
        elif isinstance(item, (int, float, np.number, bool)):
            found[name] = np.asarray(item)
    return found


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _condition_description(name, axis):
    """Short plain-language descriptions for the W7 condition names."""
    axis_text = {"both": "row and column", "row": "row", "column": "column"}[axis]
    if name == "intact":
        return "Original pretrained model; no intervention."
    if name == "embed_zero":
        return "Zero the learned patch-position embeddings."
    if name == "embed_perm":
        return "Shuffle learned patch-position embeddings across patch slots."
    if name.startswith("recon_err"):
        return "Pass the residual through the SAE and add back its reconstruction error; this is the identity-preserving SAE control."
    if name.startswith("recon"):
        return "Replace the block-2 residual with its SAE reconstruction; no SAE latents are removed."
    if name.startswith("pos_zero_err"):
        return f"Zero the selected {axis_text}-position latents, decode with the SAE, and add back the original SAE reconstruction error."
    if name.startswith("pos_zero"):
        return f"Zero the selected {axis_text}-position latents and decode with the SAE; the reconstruction error is not added back."
    if name.startswith("pos_mean_err"):
        return f"Replace selected {axis_text}-position latents by their mean activation and add back the SAE reconstruction error."
    if name.startswith("pos_resample_samepos_err"):
        return f"Borrow selected {axis_text}-position latents from another source image at the same patch slots; add back the SAE reconstruction error."
    if name.startswith("pos_resample_diffpos_err"):
        return f"Shuffle selected {axis_text}-position latents across patch slots within each source image; keep prefix tokens fixed and add back the SAE reconstruction error."
    if name.startswith("rand_uniform"):
        return "Zero the same number of uniformly selected SAE latents as the selected positional set."
    if name.startswith("rand_matched_"):
        return "Zero a random SAE feature set matched to the selected positional set by firing rate and activation mass."
    return "W7 APE intervention; see the condition name and selected axis."


def _metric_label(name, task):
    labels = {
        "miou": "Mean intersection over union",
        "pixel_accuracy": "Pixel accuracy",
        "tracking": "Placement tracking along the moved axis",
        "leak": "Unintended movement along the other axis",
        "direction": "Correct movement direction",
        "side": "Predictions on the correct side of the pair midpoint",
        "gain": "Error reduction against the constant training-set guess",
        "error": "Absolute coordinate prediction error",
    }
    for prefix, label in labels.items():
        if name == prefix or name.startswith(prefix + "_"):
            detail = name[len(prefix):].strip("_").replace("_", " ")
            if detail:
                return f"{label} ({detail})"
            return label
    return name.replace("_", " ").capitalize()


def _metric_unit(name, task):
    if name.startswith("tracking_") or name.startswith("leak_"):
        return "% of true move"
    if name.startswith("error_") or name.startswith("gain_"):
        return "% of image side"
    return "%"


def _metric_records(metrics, dataset):
    """Replace compact (estimate, SE) tuples with named, self-describing fields."""
    result = {}
    for task, values in metrics.items():
        result[task] = {}
        for name, pair in values.items():
            estimate, standard_error = pair
            result[task][name] = {
                "label": _metric_label(name, task),
                "estimate": float(estimate),
                "standard_error": float(standard_error),
                "unit": _metric_unit(name, task),
            }
    return result


def _difference_records(comparison, dataset):
    result = {}
    for task, values in comparison.items():
        result[task] = {}
        for name, pair in values.items():
            difference, standard_error = pair
            result[task][name] = {
                "label": _metric_label(name, task),
                "difference": float(difference),
                "standard_error": float(standard_error),
                "unit": _metric_unit(name, task),
            }
    return result


def _save_condition(output_dir, stem, condition, task_outputs):
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", condition)
    path = output_dir / "outputs" / f"{stem}__{safe}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for task, output in task_outputs.items():
        arrays.update(_flatten_arrays(output, task))
    np.savez_compressed(path, **arrays)
    return path


def _score_condition(backbone, data, dataset, head, condition, placement_condition,
                     batch_size, placement_batch_size, evaluation_limit, placement_limit):
    if dataset == "pets":
        natural = suite.predict(
            backbone, data, head, tasks=("segmentation", "box_centre"),
            intervention=lambda _model: condition(backbone.model), limit=evaluation_limit,
            batch_size=batch_size,
        )
        placement = suite.predict(
            backbone, data, head, tasks=("placement",),
            intervention=lambda _model: placement_condition(backbone.model),
            limit=placement_limit, batch_size=placement_batch_size,
        )
        outputs = {**natural, **placement}
        metrics = {task: suite.summarise(task, value, head) for task, value in outputs.items()}
    else:
        output = scenes.predict(backbone, data, head, intervention=lambda _model: condition(backbone.model),
                                limit=evaluation_limit, batch_size=batch_size)
        outputs = {"scene_parsing": output}
        metrics = {"scene_parsing": scenes.summarise(output)}
    return metrics, outputs


def _paired(dataset, task, first, second, head):
    if dataset == "pets":
        return suite.compare(task, first, second, head)
    return scenes.compare(first, second)


def run_model(
    model,
    dataset="pets",
    resolution=224,
    axis="both",
    sae_configs=None,
    data_root=None,
    output_dir=None,
    batch_size=None,
    placement_limit=None,
    pilot=False,
    pilot_images=1000,
    latent_stat_images=200,
):
    """Run the W7 APE interventions with frozen dense readouts.

    ``dataset`` is ``"pets"`` or ``"ade20k"``. ``pilot=True`` caps each
    evaluation task at ``pilot_images`` test images (1,000 by default). Pet runs report the three
    existing dense tasks; ADE20K runs scene mIoU and pixel accuracy. Resolution
    selects the corresponding frozen head when available, otherwise the 224px
    head is carried over and recorded as such.
    """
    key = str(model).strip().lower()
    if key not in w7.MODELS:
        raise ValueError(f"model must be one of {_APE_MODELS}, got {model!r}")
    dataset = _dataset_key(dataset)
    axis = str(axis).strip().lower()
    if axis not in {"both", "row", "column"}:
        raise ValueError("axis must be 'both', 'row', or 'column'")
    resolution = int(resolution)
    if resolution not in (224, 320, 448):
        raise ValueError("resolution must be one of 224, 320, or 448 pixels")
    pilot = bool(pilot)
    if pilot:
        pilot_images = int(pilot_images)
        if pilot_images < 1:
            raise ValueError("pilot_images must be positive when pilot=True")
        evaluation_limit = pilot_images
        effective_placement_limit = min(int(placement_limit), pilot_images) if placement_limit else pilot_images
    else:
        evaluation_limit = None
        effective_placement_limit = placement_limit
    if sae_configs is None:
        sae_configs = w7.SAE_CONFIGS
    sae_configs = [tuple(map(int, config)) for config in sae_configs]

    data = _load_data(dataset, resolution, data_root)
    backbone = dense_backbones.load_backbone(key, size=resolution)
    expected_checkpoint = w7.MODELS[key]["name"]
    actual_checkpoint = dense_backbones.MODELS[key][0]
    if expected_checkpoint != actual_checkpoint:
        raise RuntimeError(f"W7/dense checkpoint mismatch: {expected_checkpoint!r} != {actual_checkpoint!r}")
    head, head_resolution, head_path = _head(key, dataset, resolution)
    batch_size = int(batch_size or max(1, 64 * pet_data.SIZE**2 // resolution**2))
    placement_batch_size = _balanced_placement_batch(data, effective_placement_limit, batch_size) if dataset == "pets" else None

    configured_output = os.environ.get("W7_DENSE_OUTPUT") or os.environ.get("W7_DENSE_OUT")
    output_root = Path(output_dir or configured_output or (
        _SRC.parents[1] / "results" / "runs" / _DATASETS[dataset] / "dense_prediction" / "w7_ape"
    ))
    output_root.mkdir(parents=True, exist_ok=True)
    run_variant = f"pilot_{pilot_images}" if pilot else "full"
    placement_limit_is_custom = (
        effective_placement_limit != pilot_images if pilot else
        effective_placement_limit not in (None, suite.N_PLACEMENT_TEST)
    )
    if dataset == "pets" and placement_limit_is_custom:
        run_variant += f"_placement_{effective_placement_limit}"
    stem = f"{dataset}_{key}_{resolution}_{axis}_{run_variant}"
    json_path = output_root / f"{stem}.json"
    result = {
        "experiment": "w7_dense_ape",
        "run_variant": run_variant,
        "model": key,
        "checkpoint": expected_checkpoint,
        "dataset": dataset,
        "resolution": resolution,
        "axis": axis,
        "head_resolution": head_resolution,
        "head_path": str(head_path),
        "head_digest": hashlib.sha256(
            b"".join(np.ascontiguousarray(v).tobytes() for v in (head.w, head.b))
        ).hexdigest()[:16] if dataset == "ade20k" else head.digest(),
        "sae_configs": [list(c) for c in sae_configs],
        "conditions": {},
        "paired_vs_intact": {},
        "primary_pairwise_controls": {},
        "saes": {},
        "skipped_saes": {},
        "protocol": {
            "pilot_mode": pilot,
            "pilot_images_per_task": pilot_images if pilot else None,
            "evaluation_image_limit": evaluation_limit,
            "batch_size": batch_size,
            "placement_batch_size": placement_batch_size,
            "placement_limit": effective_placement_limit or (suite.N_PLACEMENT_TEST if dataset == "pets" else None),
            "latent_stat_images_requested": latent_stat_images,
            "latent_stat_seed": w7.TORCH_SEED,
            "latent_stats_use_rpi": True,
            "head_policy": "exact resolution, otherwise carry the 224px frozen head",
            "primary_metrics": (
                ["placement.tracking_pooled_y", "placement.tracking_pooled_x",
                 "placement.tracking_prefix_y", "placement.tracking_prefix_x"]
                if dataset == "pets" else ["scene_parsing.miou"]
            ),
            "pairwise_control_orientation": "matched-random metric minus positional-ablation metric; interpret the sign using the metric direction (for example, higher tracking is better while lower error is better)",
            "metric_format": "Estimates and paired differences include an image-bootstrap or paired-image standard error, in the stated unit.",
        },
        "data_counts": (
            {part: len(data.rows(part)) for part in ("train", "dev", "test")}
            if dataset == "pets" else {part: len(data.images[part]) for part in ("train", "val")}
        ),
        "environment": {"torch": torch.__version__, "device": str(backbone.device)},
        "output_arrays": {},
    }
    output_cache = {}
    t0 = time.time()
    if pilot:
        print(f"Pilot mode: scoring up to {pilot_images} test images per task.", flush=True)

    # The direct embedding arms do not depend on an SAE and are run once.
    direct = [("intact", lambda _model: w7.Null()),
              ("embed_zero", lambda _model: w7.EmbedEdit(backbone.model, backbone.source, "zero")),
              ("embed_perm", lambda _model: w7.EmbedEdit(backbone.model, backbone.source, "perm"))]
    condition_sets = [{name: (factory, factory) for name, factory in direct}]
    sae_metadata = {}
    for k, expansion in sae_configs:
        tag = w7.sae_tag(k, expansion)
        try:
            sae, positional, checkpoint_path, selectivity_path = w7.load_sae_and_features(
                w7.MODELS[key]["seed"], k, expansion, device=backbone.device, axis=axis
            )
            stats, calibration_rows = _dense_latent_stats(
                backbone, data, dataset, sae, backbone.n_prefix, latent_stat_images, batch_size
            )
            natural_conditions, _, info = w7.sae_conditions(
                backbone.model, backbone.source, backbone.n_prefix, sae, positional, k, expansion,
                backbone.processor, resolution, latent_statistics=stats, samepos_group_size=1,
            )
            placement_conditions, _, _ = w7.sae_conditions(
                backbone.model, backbone.source, backbone.n_prefix, sae, positional, k, expansion,
                backbone.processor, resolution, latent_statistics=stats, samepos_group_size=4,
            )
            placement_by_name = dict(placement_conditions)

            def bind_sae_factory(factory):
                return lambda _model: factory()

            condition_sets.append({
                name: (
                    bind_sae_factory(natural_factory),
                    bind_sae_factory(placement_by_name.get(name, natural_factory)),
                )
                for name, natural_factory in natural_conditions
            })
            info.update({
                "checkpoint": str(checkpoint_path),
                "selectivity_path": str(selectivity_path),
                "k": k,
                "expansion": expansion,
                "axis": axis,
                "latent_calibration_split": "train",
                "latent_calibration_source_rows": calibration_rows,
                "latent_calibration_images": min(latent_stat_images, len(calibration_rows)),
            })
            sae_metadata[tag] = info
        except FileNotFoundError as error:
            result["skipped_saes"][tag] = repr(error)
            continue

    # Existing W7 filter remains useful for short notebook runs, now keyed by
    # the same condition names as the original experiment.
    requested = {v for v in os.environ.get("W7_ONLY", "").split(",") if v}
    conditions = {}
    for group in condition_sets:
        for name, factories in group.items():
            if requested and name not in requested and name != "intact":
                continue
            conditions[name] = factories
    if requested and not (set(conditions) - {"intact"}) and "intact" not in requested:
        raise ValueError(f"W7_ONLY did not match a condition: {sorted(requested)}")
    if not conditions:
        raise ValueError("W7_ONLY filtered out every condition")

    for condition_index, (name, (factory, placement_factory)) in enumerate(conditions.items(), start=1):
        started = time.time()
        print(f"[{condition_index}/{len(conditions)}] Running condition: {name}", flush=True)
        try:
            metrics, outputs = _score_condition(
                backbone, data, dataset, head, factory, placement_factory, batch_size,
                placement_batch_size, evaluation_limit, effective_placement_limit,
            )
            result["conditions"][name] = {
                "description": _condition_description(name, axis),
                "metrics": _metric_records(metrics, dataset),
                "images_scored": {task: int(len(output["rows"])) for task, output in outputs.items()},
                "runtime_seconds": round(time.time() - started, 1),
            }
            if name == "intact" or name.startswith("pos_zero"):
                output_cache[name] = outputs
            if name == "intact":
                output_cache["intact"] = outputs
            else:
                if "intact" not in output_cache:
                    raise RuntimeError("intact dense baseline must run before edited conditions")
                comparisons = {}
                if dataset == "pets":
                    for task, output in outputs.items():
                        # Each Pet task has its own row set: box-centre omits
                        # images without valid boxes, while segmentation keeps
                        # every test image. Pair each task with its own baseline.
                        base = output_cache["intact"][task]
                        comparisons[task] = _paired(dataset, task, base, output, head)
                elif "scene_parsing" in outputs:
                    comparisons["scene_parsing"] = _paired(
                        dataset, "scene_parsing", output_cache["intact"]["scene_parsing"],
                        outputs["scene_parsing"], head
                    )
                result["paired_vs_intact"][name] = {
                    "contrast": "intact score minus this condition's score",
                    "metrics": _difference_records(comparisons, dataset),
                }
            output_path = _save_condition(output_root, stem, name, outputs)
            result["output_arrays"][name] = str(output_path)
        except Exception as error:
            result["conditions"][name] = {
                "description": _condition_description(name, axis),
                "error": repr(error),
                "runtime_seconds": round(time.time() - started, 1),
            }
            print(f"[{condition_index}/{len(conditions)}] Condition failed: {name} ({error!r})", flush=True)
            raise

        print(
            f"[{condition_index}/{len(conditions)}] Finished condition: {name} "
            f"in {time.time() - started:.1f}s",
            flush=True,
        )

        # Positive values mean positional ablation costs more than its matched
        # random control. Compute paired differences on the same images.
        config_tag = "" if "_top" not in name else name[name.rfind("_top") :]
        if name.startswith("rand_matched_0_err"):
            pos_name = f"pos_zero_err{config_tag}"
            if pos_name in output_cache:
                comparison = {
                    task: _paired(dataset, task, outputs[task], output_cache[pos_name][task], head)
                    for task in outputs
                }
                result["primary_pairwise_controls"][f"{name}_minus_{pos_name}"] = {
                    "contrast": "matched-random error-preserving control minus positional error-preserving edit",
                    "metrics": _difference_records(comparison, dataset),
                }
        elif name.startswith("rand_matched_") and "_err" not in name:
            pos_name = f"pos_zero{config_tag}"
            if pos_name in output_cache:
                comparison = {
                    task: _paired(dataset, task, outputs[task], output_cache[pos_name][task], head)
                    for task in outputs
                }
                result["primary_pairwise_controls"][f"{name}_minus_{pos_name}"] = {
                    "contrast": "matched-random control minus positional-feature edit",
                    "metrics": _difference_records(comparison, dataset),
                }

        result["saes"] = _jsonable(sae_metadata)
        result["runtime_s"] = round(time.time() - t0, 1)
        temp = json_path.with_suffix(".json.part")
        temp.write_text(json.dumps(_jsonable(result), indent=2))
        temp.replace(json_path)

    # Explicit pairwise positional-vs-random values, using per-image metrics.
    # The generic paired_vs_intact values above remain the primary saved record.
    result["runtime_s"] = round(time.time() - t0, 1)
    result["result_file"] = str(json_path)
    temp = json_path.with_suffix(".json.part")
    temp.write_text(json.dumps(_jsonable(result), indent=2))
    temp.replace(json_path)
    print(f"Saved W7 dense APE results to {json_path}", flush=True)
    return result


def run_models(models=None, **kwargs):
    """Run multiple W7 APE checkpoint names, returning results keyed by model."""
    return {name: run_model(name, **kwargs) for name in (models or _APE_MODELS)}
