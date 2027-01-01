"""Shared W7 spatial necessity/sufficiency experiment orchestration."""
from contextlib import contextmanager, nullcontext
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import torch

from experiments import common
from experiments.rope import w7_spatial_probe_core as spatial
from experiments.rope import w7_imagenet_sufficiency as imagenet
from experiments.rope import w7_sufficiency_readouts as reads
from experiments.rope import w7_controls_ape as w7
from experiments.rope import w7_dense_decomposition as decomposition
from experiments.rope import w7_decomposition_core as pe
from experiments.rope.w7_sufficiency_core import paired_restore


@contextmanager
def ablate(backbone, sae, indices):
    features = torch.as_tensor(indices, device=backbone.device, dtype=torch.long)
    def edit(_module, inputs):
        x = inputs[0]
        patches = x[:, backbone.n_prefix:]
        z = sae._apply_sparsity(sae.preactivation(patches)).index_select(-1, features)
        out = x.clone()
        out[:, backbone.n_prefix:] -= z @ sae.W_dec.index_select(0, features)
        return (out,) + tuple(inputs[1:])
    handle = backbone.blocks[w7.SAE_LAYER].register_forward_pre_hook(edit)
    try:
        yield
    finally:
        handle.remove()


def write(path, data):
    tmp = path.with_suffix(".json.part")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def run(mode, model, resolution=224, sae_configs=None, number_images=1000, pilot=False,
        pilot_images=100, calibration_images=200, probe_layer=2, probe_passes=20,
        probe_batch_size=2048, batch_size=32, seed=0, pair_limit=None, output_dir=None, cache_dir=None,
        device=None):
    if mode not in ("necessity", "sufficiency"):
        raise ValueError(mode)
    key = str(model).lower().strip()
    if key not in w7.MODELS:
        raise ValueError(f"unknown model {model}")
    resolution = int(resolution)
    if resolution not in (224, 320, 448):
        raise ValueError("resolution must be 224, 320 or 448")
    n = int(pilot_images if pilot else number_images)
    if n < 5 or min(int(calibration_images), int(probe_passes), int(probe_batch_size), int(batch_size)) < 1:
        raise ValueError("need >=5 images and positive calibration, batch sizes and passes")
    if pair_limit is not None and int(pair_limit) < 1:
        raise ValueError("pair_limit must be positive or None")
    configs = [tuple(map(int, c)) for c in (sae_configs or [(64, 5)])]
    if len(set(configs)) != len(configs) or any(len(c) != 2 or min(c) < 1 for c in configs):
        raise ValueError("invalid SAE configurations")
    imagenet._check_files(key, configs, "both")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    backbone, proc = imagenet.load_backbone(key, resolution, device)
    if not w7.SAE_LAYER <= int(probe_layer) < len(backbone.blocks):
        raise ValueError("probe_layer must be at or after the SAE block")
    side = resolution // 16
    root = Path(output_dir or os.environ.get("W7_SPATIAL_PROBE_OUTPUT") or
                Path(common.RESULTS_DIR) / "runs" / "imagenet1k_val" / "rope_interventions" /
                ("w7_spatial_" + mode))
    root.mkdir(parents=True, exist_ok=True)
    protocol = dict(number_images=n, requested_number_images=int(number_images), pilot=bool(pilot),
        calibration_images=int(calibration_images), probe_layer=int(probe_layer),
        probe_passes=int(probe_passes), probe_batch_size=int(probe_batch_size),
        batch_size=int(batch_size), seed=int(seed), pair_limit=None if pair_limit is None else int(pair_limit), rpi_seed=w7.TORCH_SEED,
        split="60/20/20 by image; validation selects epoch", calibration_split="separate initial stream images",
        probe="linear exact patch-index classifier; refit and fixed intact weights and normalization",
        mapping="Unique IDs from selectivity row/column lists; preferred axis is maximum mean intact RPI activation on calibration images",
        rpi="batch-shared patch permutation; paired donor replays recipient permutation",
        effect="necessity: intact accuracy minus ablated; sufficiency: restored minus no-PE accuracy",
        overlap="pairs with identical feature ID skipped; tied preferred locations excluded and recorded",
        uncertainty="descriptive held-out accuracy; no independent-seed confidence interval")
    sig = hashlib.sha256(json.dumps([protocol, configs], sort_keys=True).encode()).hexdigest()[:10]
    stem = f"{mode}_{key}_{resolution}_{'pilot' if pilot else 'full'}_{sig}"
    path = root / (stem + ".json")
    result = dict(experiment="w7_spatial_" + mode, model=key, checkpoint=w7.MODELS[key]["name"],
                  resolution=resolution, protocol=protocol, saes={}, conditions={}, pairs={},
                  result_file=str(path), singles={}, summary={})
    start_time = time.perf_counter()
    state = {"active": False}
    maps = {}
    with tempfile.TemporaryDirectory(dir=cache_dir) as folder:
        cal_n = int(calibration_images)
        images, labels = reads.cache_images(w7.imagenet_dataset(), proc, backbone.source, n + cal_n, folder, batch_size)
        calibration = images[:cal_n]
        images = images[cal_n:]
        result["label_sha256"] = hashlib.sha256(labels[cal_n:].tobytes()).hexdigest()
        result["calibration_label_sha256"] = hashlib.sha256(labels[:cal_n].tobytes()).hexdigest()

        def score(name, context, baseline=None):
            print(f"Running {name}", flush=True)
            with tempfile.TemporaryDirectory(dir=folder) as sub:
                acts = spatial.collect(backbone, images, n, batch_size, int(probe_layer),
                                       w7.TORCH_SEED, state, context, Path(sub) / "acts.npy")
                refit, fixed, fitted, info = spatial.probe(acts, backbone.device, int(seed),
                    int(probe_passes), int(probe_batch_size), fixed=anchor)
                del acts
            out = root / "outputs" / f"{stem}__{name}.npz"
            out.parent.mkdir(exist_ok=True)
            np.savez_compressed(out, refit_confusion=refit, fixed_confusion=fixed)
            maps[name] = dict(refit=spatial.accuracy_map(refit), fixed=spatial.accuracy_map(fixed))
            result["conditions"][name] = dict(refit_accuracy=float(maps[name]["refit"].mean()),
                fixed_accuracy=float(maps[name]["fixed"].mean()), probe=info, confusion_file=str(out))
            write(path, result)
            return fitted

        anchor = None
        anchor = score("intact", lambda: nullcontext())
        if mode == "sufficiency":
            score("embed_zero", lambda: pe.patch_pe(backbone.model, backbone.source, backbone.n_prefix, "zero"))
        for k, expansion in configs:
            tag = w7.sae_tag(k, expansion)
            sae, _, ckpt, sel = w7.load_sae_and_features(w7.MODELS[key]["seed"], k, expansion,
                                                         device=backbone.device)
            pairs = spatial.feature_ids(sel)
            rp, cp, fire, mass = spatial.calibrate(backbone, sae, calibration, cal_n, batch_size, side, w7.TORCH_SEED)
            all_rows, all_cols = spatial.assign(pairs, rp, cp)
            rows = [r for r in all_rows if r["identifiable"]]
            cols = [c for c in all_cols if c["identifiable"]]
            if not rows or not cols:
                raise ValueError("no uniquely preferred row or column features on calibration images")
            union = set(int(f) for v in pairs.values() for f in v)
            ids = sorted(union)
            random_ids = decomposition._matched(ids, union, fire, mass)[0]
            matched = dict(zip(ids, random_ids))
            result["saes"][tag] = dict(checkpoint=str(ckpt), selectivity=str(sel),
                row_features=all_rows, column_features=all_cols, matched_features=matched,
                shared_ids=sorted({r["feature"] for r in rows} & {c["feature"] for c in cols}))
            def context(features, shuffled=False):
                if mode == "necessity":
                    return ablate(backbone, sae, features)
                return paired_restore(backbone, sae, features, shuffled=shuffled, seed=int(seed), donor_state=state)

            singles = {}
            for feature in sorted({r["feature"] for r in rows + cols}):
                name = f"{tag}_single_{feature}"
                score(name, lambda f=feature: context([f]))
                singles[feature] = name
                score(name + "_matched", lambda f=feature: context([matched[f]]))

            base = "intact" if mode == "necessity" else "embed_zero"
            def effect(name, readout):
                a, b = maps[name][readout], maps[base][readout]
                return b-a if mode == "necessity" else a-b
            for axis_name, features in (("row", rows), ("column", cols)):
                for feature in features:
                    fid, loc = feature["feature"], feature["preferred"]
                    name = singles[fid]
                    for readout in ("refit", "fixed"):
                        def axis_score(d):
                            grid = d.reshape(side, side)
                            line = grid[loc, :].mean() if axis_name == "row" else grid[:, loc].mean()
                            others = np.delete(grid, loc, axis=0 if axis_name == "row" else 1).mean()
                            return dict(preferred=float(line), other=float(others), specificity=float(line-others))
                        entry = result["singles"].setdefault(f"{tag}_{axis_name}_{fid}", {})
                        entry[readout] = dict(feature=fid, axis=axis_name, preferred=loc,
                            condition=name, effect=axis_score(effect(name, readout)),
                            matched_effect=axis_score(effect(name+"_matched", readout)))
            candidates = [(r, c) for r in rows for c in cols if r["feature"] != c["feature"]]
            if pair_limit is not None and len(candidates) > int(pair_limit):
                order = np.random.default_rng(int(seed)).choice(len(candidates), size=int(pair_limit), replace=False)
                candidates = [candidates[i] for i in sorted(order)]
            for row, col in candidates:
                r, c = row["feature"], col["feature"]
                name = f"{tag}_r{r}_c{c}"
                print(f"{tag}: row feature {r} at {row['preferred']}, column feature {c} at {col['preferred']}", flush=True)
                score(name, lambda r=r, c=c: context([r, c]))
                score(name + "_matched", lambda r=r, c=c: context([matched[r], matched[c]]))
                if mode == "sufficiency":
                    score(name + "_shuffled", lambda r=r, c=c: context([r, c], True))
                record = dict(row_feature=r, column_feature=c, row=row["preferred"], column=col["preferred"],
                              condition=name, matched_condition=name+"_matched")
                if mode == "sufficiency":
                    record["shuffled_condition"] = name + "_shuffled"
                for readout in ("refit", "fixed"):
                    d = effect(name, readout)
                    dr = effect(singles[r], readout)
                    dc = effect(singles[c], readout)
                    dm = effect(name + "_matched", readout)
                    loc = lambda x: spatial.specificity(x, row["preferred"], col["preferred"])
                    record[readout] = dict(pair=loc(d), row_only=loc(dr), column_only=loc(dc),
                        matched=loc(dm), pair_minus_matched=loc(d-dm),
                        factorial_interaction=loc(d-dr-dc))
                    if mode == "sufficiency":
                        record[readout]["shuffled"] = loc(effect(name+"_shuffled", readout))
                result["pairs"][name] = record
                write(path, result)
            selected = [v for v in result["pairs"].values() if v["condition"].startswith(tag + "_")]
            if selected:
                result["summary"][tag] = {}
                for readout in ("refit", "fixed"):
                    result["summary"][tag][readout] = {
                        contrast: {metric: float(np.mean([v[readout][contrast][metric] for v in selected]))
                                   for metric in selected[0][readout][contrast]}
                        for contrast in selected[0][readout]
                    }
                result["summary"][tag]["pair_count"] = len(selected)
            write(path, result)
            del sae
        del calibration, images
    result["runtime_seconds"] = round(time.perf_counter()-start_time, 2)
    write(path, result)
    print(f"Saved {path}", flush=True)
    return result
