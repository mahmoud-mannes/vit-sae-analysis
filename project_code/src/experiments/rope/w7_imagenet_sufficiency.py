"""W7 sufficiency on ImageNet-1K, with layerwise SSDC and position probes.

    from experiments.rope.w7_imagenet_sufficiency import run_model
    run_model("supervised", axis="both", pilot=True, pilot_images=100)
"""
import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import torch

from dense_prediction.backbones import Backbone
from main.load_models import load_ape, load_ape_timm
from experiments import common
from experiments.rope import w7_controls_ape as w7
from experiments.rope import w7_decomposition_core as core
from experiments.rope import w7_dense_decomposition as decomposition
from experiments.rope import w7_sufficiency_readouts as readouts
from experiments.rope.w7_sufficiency_core import paired_restore

DESCRIPTIONS = {
    "intact": "Original model and patch positional embeddings.",
    "embed_zero": "Zero input patch positional embeddings, preserving prefix embeddings.",
    "restore_positional": "With patch PE zeroed, replace selected block-2 decoder contributions with intact targets from the same input.",
    "restore_matched_random": "Apply the same transfer to non-positional features matched on W7 ImageNet validation RPI firing rate and activation mass.",
    "restore_positional_shuffled": "Transfer intact positional targets permuted across patch slots within the same input.",
}
PAIRS = (
    ("restore_positional", "embed_zero"),
    ("restore_matched_random", "embed_zero"),
    ("restore_positional", "restore_matched_random"),
    ("restore_positional", "restore_positional_shuffled"),
    ("intact", "restore_positional"),
)


def _check_files(key, configs, axis):
    """Fail before downloading ImageNet or running expensive baselines."""
    model_seed = w7.MODELS[key]["seed"]
    for k, expansion in configs:
        checkpoint = w7.sae_checkpoint_file(model_seed, k, expansion)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"missing SAE checkpoint {checkpoint}; set W7_SAE_DIR before import")
        selectivity = w7.selectivity_file(model_seed, k, expansion)
        for which in {axis, "both"}:
            if not w7.load_top_features(str(selectivity), "APE", w7.SAE_LAYER, axis=which):
                raise ValueError(f"no {which} features in {selectivity}")

def load_backbone(key, resolution, device):
    spec = w7.MODELS[key]
    if spec["loader"] == "hf":
        model, proc, source = load_ape(spec["name"], device=device, half=False)
        proc.size = {"height": resolution, "width": resolution}
        proc.crop_size = {"height": resolution, "width": resolution}
    else:
        model, proc, source = load_ape_timm(spec["name"], device=device, half=False, input_size=resolution)
    return Backbone(key, model.float().eval(), source, "ape", (), ()), proc


def _write(path, result):
    tmp = path.with_suffix(".json.part")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _layers(value, count):
    if isinstance(value, str):
        if value != "all":
            raise ValueError("probe_layers must be 'all' or a sequence of block indices")
        return list(range(count))
    layers = list(map(int, value))
    if not layers or len(set(layers)) != len(layers) or min(layers) < 0 or max(layers) >= count:
        raise ValueError(f"probe_layers must be unique block indices in [0, {count})")
    return sorted(layers)


def _accuracy_record(correct):
    n = len(correct)
    p = float(correct.mean())
    se = float(correct.astype(float).std(ddof=1) / np.sqrt(n)) if n > 1 else None
    return dict(top1_percent=100*p, standard_error_percentage_points=None if se is None else 100*se,
                images=n)


def _contrast(first, second):
    out = {"ssdc_by_layer": [a-b for a, b in zip(first["ssdc_by_layer"], second["ssdc_by_layer"])],
           "probe_test_accuracy_difference": {}}
    for layer, probes in first["probes"].items():
        out["probe_test_accuracy_difference"][layer] = {
            name: value["test_accuracy"] - second["probes"][layer][name]["test_accuracy"]
            for name, value in probes.items()
        }
    return out


def run_model(model, resolution=224, axis="both", sae_configs=None, *,
              accuracy_images=None, ssdc_images=1000, probe_images=1000,
              latent_stat_images=200, probe_layers="all", probe_passes=20,
              probe_batch_size=512, probe_lr=5e-3, probe_weight_decay=0.01,
              batch_size=None, seed=0, matched_draw=0, pilot=False, pilot_images=1000,
              output_dir=None, cache_dir=None, device=None):
    """Run the five W7 conditions with native ImageNet accuracy and layerwise readouts.

    Pilot caps all readout sample sizes except SAE matching calibration.
    DINO has no native ImageNet classifier and its top-1 is reported as unavailable.
    """
    key = str(model).strip().lower()
    if key not in w7.MODELS:
        raise ValueError(f"unknown model {model!r}; choose from {tuple(w7.MODELS)}")
    resolution, axis = int(resolution), str(axis).lower()
    if resolution not in (224, 320, 448) or axis not in ("both", "row", "column"):
        raise ValueError("resolution must be 224/320/448 and axis both/row/column")
    configs = [tuple(map(int, c)) for c in (w7.SAE_CONFIGS if sae_configs is None else sae_configs)]
    if not configs or len(set(configs)) != len(configs) or any(len(c) != 2 or min(c) < 1 for c in configs):
        raise ValueError("sae_configs must contain unique positive (topk, expansion) pairs")
    if not 0 <= int(matched_draw) < 5:
        raise ValueError("matched_draw must be 0 through 4")
    n_acc = w7.MODELS[key]["n_acc"] if accuracy_images is None else int(accuracy_images)
    if key == "dino" and n_acc:
        raise ValueError("DINO has no native ImageNet classifier; use accuracy_images=0 or None")
    n_ss, n_pr, n_stats = int(ssdc_images), int(probe_images), int(latent_stat_images)
    if n_acc < 0 or n_ss < 1 or n_pr < 5 or n_stats < 1:
        raise ValueError("accuracy count must be >=0, SSDC/calibration >=1 and probes >=5")
    if pilot:
        if int(pilot_images) < 5:
            raise ValueError("pilot_images must be at least 5")
        n_acc, n_ss, n_pr = (min(n, int(pilot_images)) for n in (n_acc, n_ss, n_pr))
    batch_size = max(1, 64 * 224**2 // resolution**2) if batch_size is None else int(batch_size)
    if batch_size < 1 or int(probe_passes) < 1 or int(probe_batch_size) < 1:
        raise ValueError("batch sizes and probe_passes must be positive")
    _check_files(key, configs, axis)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    backbone, proc = load_backbone(key, resolution, device)
    layers = _layers(probe_layers, len(backbone.blocks))
    root = Path(output_dir or os.environ.get("W7_IMAGENET_SUFFICIENCY_OUTPUT") or
                (Path(common.RESULTS_DIR) / "runs" / "imagenet1k_val" / "rope_interventions" / "w7_sufficiency"))
    root.mkdir(parents=True, exist_ok=True)
    protocol = dict(accuracy_images=n_acc, ssdc_images=n_ss, probe_images=n_pr,
        latent_stat_images=n_stats, batch_size=batch_size, probe_layers=layers,
        probe_passes=int(probe_passes), probe_batch_size=int(probe_batch_size),
        probe_lr=float(probe_lr), probe_weight_decay=float(probe_weight_decay),
        probe_split="60/20/20 by image, validation-selected epoch, test accuracy",
        probe_targets="exact patch index, row, column; prefix excluded",
        probe_site="attention input at each selected block; pre-intervention probes reused from embed_zero",
        ssdc_site="attention input at every block, patch-only Manhattan SSDC",
        rpi="W7 batch-shared patch permutation; donor and recipient replay the same permutation",
        accuracy="native ImageNet head on unpermuted images" if n_acc else "not scored",
        seed=int(seed), rpi_seed=w7.TORCH_SEED, matched_draw=int(matched_draw),
        pilot=bool(pilot), pilot_images=int(pilot_images) if pilot else None,
        restoration="x_noPE + (z_intact[S] - z_noPE[S]) @ W_dec[S]; patches only",
        sample_order="first N images in the W7 ImageNet validation stream")
    signature = hashlib.sha256(json.dumps([protocol, configs], sort_keys=True).encode()).hexdigest()[:10]
    stem = f"imagenet1k_{key}_{resolution}_{axis}_{'pilot' if pilot else 'full'}_{signature}"
    path = root / f"{stem}.json"
    result = dict(experiment="w7_imagenet_sufficiency", model=key, checkpoint=w7.MODELS[key]["name"],
        resolution=resolution, axis=axis, sae_configs=configs, protocol=protocol,
        saes={}, conditions={}, primary_pairwise_controls={}, output_arrays={}, result_file=str(path))
    if not n_acc:
        result["accuracy_unavailable_reason"] = ("DINO has no native ImageNet classification head."
            if key == "dino" else "ImageNet accuracy was disabled.")
    started = time.perf_counter()
    count = max(n_acc, n_ss, n_pr, n_stats)
    correct = {}
    state = {"active": False}
    total = 2 + 3 * len(configs)
    index = 0

    def score(name, make_context, folder):
        nonlocal index
        index += 1
        t = time.perf_counter()
        print(f"[{index}/{total}] Running {name}", flush=True)
        try:
            geometry_norm = dict(sum_squared=0., patches=0)
            accuracy_norm = dict(sum_squared=0., patches=0)
            def intervention():
                return make_context(geometry_norm)
            reuse_early = name.startswith("restore_")
            fit_layers = [i for i in layers if not reuse_early or i >= w7.SAE_LAYER]
            with tempfile.TemporaryDirectory(dir=folder) as geometry_dir:
                scores, files = readouts.collect_geometry(backbone, images, n_ss, n_pr, fit_layers,
                    batch_size, w7.TORCH_SEED, state, geometry_dir, intervention)
                probes = {str(layer): readouts.fit_layer_probes(files[layer], backbone.device,
                    seed=int(seed), passes=int(probe_passes), batch_size=int(probe_batch_size),
                    lr=float(probe_lr), weight_decay=float(probe_weight_decay)) for layer in fit_layers}
                del files
            if reuse_early:
                for layer in layers:
                    if layer < w7.SAE_LAYER:
                        probes[str(layer)] = result["conditions"]["embed_zero"]["probes"][str(layer)]
                probes = {str(layer): probes[str(layer)] for layer in layers}
            rec = dict(description=DESCRIPTIONS[name.split("__")[0]], ssdc_by_layer=scores,
                       ssdc_summary=common.summarize_ssdc(scores), probes=probes, top1=None)
            if n_acc:
                c = readouts.accuracy(backbone, images, labels, n_acc, batch_size, lambda: make_context(accuracy_norm))
                correct[name] = c
                rec["top1"] = _accuracy_record(c)
                arr_path = root / "outputs" / f"{stem}__{name}.npz"
                arr_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(arr_path, labels=labels[:n_acc], correct=c)
                result["output_arrays"][name] = str(arr_path)
            if name.startswith("restore_"):
                rec["correction_rms_l2_per_patch"] = {
                    "rpi": (geometry_norm["sum_squared"] / geometry_norm["patches"]) ** 0.5,
                    "natural": (accuracy_norm["sum_squared"] / accuracy_norm["patches"]) ** 0.5 if n_acc else None,
                }
            rec["runtime_seconds"] = round(time.perf_counter()-t, 2)
            result["conditions"][name] = rec
            for a, b in PAIRS:
                suffix = name[name.find("__"):] if "__" in name else ""
                first = a + suffix if a.startswith("restore_") else a
                second = b + suffix if b.startswith("restore_") else b
                if name not in (first, second) or first not in result["conditions"] or second not in result["conditions"]:
                    continue
                diff = _contrast(result["conditions"][first], result["conditions"][second])
                if n_acc:
                    d = correct[first].astype(float) - correct[second].astype(float)
                    diff["top1_difference_percentage_points"] = 100*float(d.mean())
                    diff["top1_paired_standard_error_percentage_points"] = (
                        100*float(d.std(ddof=1)/np.sqrt(len(d))) if len(d) > 1 else None)
                result["primary_pairwise_controls"][f"{first}_minus_{second}"] = diff
            _write(path, result)
        except Exception as exc:
            result["failure"] = dict(condition=name, error=repr(exc))
            _write(path, result)
            print(f"Condition failed: {name} ({exc!r})", flush=True)
            raise
        print(f"[{index}/{total}] Finished {name} in {time.perf_counter()-t:.1f}s", flush=True)

    with tempfile.TemporaryDirectory(dir=cache_dir) as folder:
        print(f"Caching {count} preprocessed ImageNet validation images in {folder}", flush=True)
        dataset = w7.imagenet_dataset()
        info = getattr(dataset, "info", None)
        result["dataset_source"] = dict(loader="w7.imagenet_dataset", split="validation",
            dataset_name=getattr(info, "dataset_name", None), builder_name=getattr(info, "builder_name", None))
        images, labels = readouts.cache_images(dataset, proc, backbone.source,
                                                count, folder, batch_size)
        result["sampled_labels"] = {"count": len(labels),
            "sha256": hashlib.sha256(labels.tobytes()).hexdigest()}
        score("intact", lambda _norm: nullcontext(), folder)
        score("embed_zero", lambda _norm: core.patch_pe(backbone.model, backbone.source, backbone.n_prefix, "zero"), folder)
        for k, expansion in configs:
            tag = w7.sae_tag(k, expansion)
            print(f"Loading and calibrating SAE {tag}", flush=True)
            sae, pos, ckpt, sel = w7.load_sae_and_features(w7.MODELS[key]["seed"], k, expansion,
                                                         device=backbone.device, axis=axis)
            union = set(w7.load_top_features(str(sel), "APE", w7.SAE_LAYER, axis="both"))
            fire, mean, mass = readouts.latent_stats(backbone, sae, images, n_stats, batch_size,
                                                     w7.SAE_LAYER, w7.TORCH_SEED)
            draws = decomposition._matched(pos, union, fire, mass)
            random = draws[int(matched_draw)]
            result["saes"][tag] = dict(k=k, expansion=expansion, checkpoint=str(ckpt), selectivity=str(sel),
                positional_features=pos, matched_random_features=random,
                positional_firing_rate=fire[pos].tolist(), matched_firing_rate=fire[random].tolist(),
                positional_mass=mass[pos].tolist(), matched_mass=mass[random].tolist())
            for name, features, shuffled in (
                ("restore_positional", pos, False), ("restore_matched_random", random, False),
                ("restore_positional_shuffled", pos, True),
            ):
                factory = lambda norm, f=features, sh=shuffled: paired_restore(
                    backbone, sae, f, shuffled=sh, seed=int(seed), norms=norm, donor_state=state)
                score(f"{name}__{tag}", factory, folder)
            del sae, fire, mean, mass
        del images
    result["runtime_seconds"] = round(time.perf_counter()-started, 2)
    _write(path, result)
    print(f"Saved W7 ImageNet sufficiency results to {path}", flush=True)
    return result


def run_models(models=None, **kwargs):
    return {model: run_model(model, **kwargs) for model in (models or tuple(w7.MODELS))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["supervised"])
    parser.add_argument("--axis", choices=["both", "row", "column"], default="both")
    parser.add_argument("--resolution", type=int, default=224)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--pilot-images", type=int, default=1000)
    parser.add_argument("--output-dir")
    parser.add_argument("--cache-dir")
    args = parser.parse_args()
    run_models(args.models, axis=args.axis, resolution=args.resolution, pilot=args.pilot,
               pilot_images=args.pilot_images, output_dir=args.output_dir, cache_dir=args.cache_dir)
