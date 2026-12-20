"""Rebuild the RoPE schedule tables from raw runs or the published pairs (NumPy only)."""

import argparse
import csv

import numpy as np

from onset_design import SETS, SWEEP, WINDOWS, conditions
from onset_eval import all_conditions
from stats import R, band, iou, load, names, verify, weights

ARMS = tuple(key for key, _, _ in all_conditions())
FIELDS = ("cm", "correct", "probe", "ssdc", "quarters", "refit", "shuffle")
FIRST_SEED = 20260908
REPEATED = ("normal", "off", "from_5", "from_6")
CALIBRATED = (*REPEATED, "from_4", "edit_6_m", "edit_6_cz")


def write(name, rows):
    with open(name + ".csv", "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def pair_ranks(x):
    # Average tied ranks in the upper triangle, without a quadratic comparison.
    _, index, counts = np.unique(x, return_inverse=True, return_counts=True)
    return (counts.cumsum() - 0.5 * counts)[index]


def shuffled_scores(folder, arm):
    i, j = np.triu_indices(196, 1)
    d = pair_ranks(-abs(i // 14 - j // 14) - abs(i % 14 - j % 14))
    values = np.empty((4 if arm in REPEATED else 1, 2))
    for k in range(len(values)):
        for col, rule in enumerate(("batch", "image")):
            path = folder / f"{rule}_{FIRST_SEED + k}_{arm}.npz"
            with np.load(path, allow_pickle=False) as raw:
                assert raw["similarity"].shape == (len(i),)
                observed = np.corrcoef(d, pair_ranks(raw["similarity"]))[0, 1]
                assert abs(observed - raw["ssdc"]) < 1e-10
                values[k, col] = raw["ssdc"].item()
    return values


def export():
    pairs = {}
    expected = {key: list(active) for key, active, mode in conditions() if mode is None}
    for model in names:
        directory = R / "onset" / model
        extra = R / "onset_control" / model
        shuffled = R / "onset_shuffle" / model
        calibration = R / "onset_threshold" / model
        verify(load(directory / "sources.json"))
        verify(load(extra / "sources.json"))
        verify(load(shuffled / "sources.json"))
        verify(load(calibration / "sources.json"))
        assert load(directory / "active_blocks.json") == expected
        for arm in ARMS:
            base = extra if arm == "without_5" else directory
            with np.load(base / f"{arm}.npz", allow_pickle=False) as batch:
                assert set(batch) == set(FIELDS) - {"refit", "shuffle"}
                for field in batch.files:
                    pairs[f"{model}_{arm}_{field}"] = batch[field]
            with np.load(extra / arm / "result.npz", allow_pickle=False) as control:
                assert control["verified"] == 3669
                pairs[f"{model}_{arm}_refit"] = control["cm"]
            pairs[f"{model}_{arm}_shuffle"] = shuffled_scores(shuffled, arm)
            if arm in CALIBRATED:
                with np.load(calibration / f"{arm}.npz", allow_pickle=False) as fitted:
                    pairs[f"{model}_{arm}_calibrated"] = fitted["cm"]
                    pairs[f"{model}_{arm}_cutoff"] = fitted["cutoff"]
                    pairs[f"{model}_{arm}_train_miou"] = fitted["train_miou"]
    np.savez_compressed("onset_pairs.npz", **pairs)


def associations(model, data, readout):
    for label, arms in (
        ("switch", SWEEP),
        ("switch_interior", SWEEP[1:-1]),
        ("five_blocks", WINDOWS),
    ):
        dense = pair_ranks([data[k][readout] for k in arms])
        for measure in (
            "ssdc",
            "ssdc_rb0",
            "ssdc_1000_image",
            "exact",
            "row",
            "column",
            "top1",
            "ssdc_q1",
            "ssdc_q2",
            "ssdc_q3",
            "ssdc_q4",
        ):
            comparison = pair_ranks([data[k][measure] for k in arms])
            yield {
                "model": model,
                "readout": readout,
                "schedule": label,
                "n_settings": len(arms),
                "metric": measure,
                "rho_with_miou": round(float(np.corrcoef(dense, comparison)[0, 1]), 7),
            }


def measures(batch):
    labels = batch["normal"]["cm"].reshape(3669, 2, 2).sum(2)
    valid = labels.sum(1)
    assert valid.shape == (3669,) and ((0 < valid) & (valid <= 224**2)).all()
    assert np.array_equal(batch["normal"]["cm"], batch["normal"]["refit"])
    assert np.array_equal(batch["off"]["shuffle"][0], batch["from_11"]["shuffle"][0])
    for field in ("ssdc", "quarters", "cm", "probe", "refit"):
        assert np.array_equal(batch["off"][field], batch["from_11"][field])
    output = {}
    for arm, values in batch.items():
        cm, correct, probe = (values[k] for k in ("cm", "correct", "probe"))
        for key in ("cm", "refit"):
            counts = values[key]
            assert counts.shape == (3669, 4)
            assert np.array_equal(counts.reshape(3669, 2, 2).sum(2), labels)
        assert correct.shape == (1024,) and np.isin(correct, [0, 1]).all()
        assert probe.shape == (1024, 3) and probe.max() <= 196
        assert values["quarters"].shape == (4,)
        assert values["shuffle"].shape == (4 if arm in REPEATED else 1, 2)
        assert (np.abs(values["shuffle"]) <= 1).all()
        exact, row, col = 100 * probe.mean(axis=0) / 196
        output[arm] = {
            "miou": iou(cm.astype(float).sum(0)),
            "miou_refit": iou(values["refit"].astype(float).sum(0)),
            "top1": 100 * correct.mean(),
            "exact": exact,
            "row": row,
            "column": col,
            "ssdc": float(values["ssdc"]),
            "ssdc_rb0": values["shuffle"][0, 0],
            "ssdc_1000_image": values["shuffle"][0, 1],
            **{f"ssdc_q{i + 1}": v for i, v in enumerate(values["quarters"])},
        }
        assert np.isfinite(list(output[arm].values())).all()
    return output


def contrasts(d, *, report_fraction):
    gap = d["normal"] - d["off"]
    yield "normal_minus_off", gap
    for arm in ("from_4", "from_5", "from_6"):
        yield arm + "_minus_off", d[arm] - d["off"]
        yield "normal_minus_" + arm, d["normal"] - d[arm]
        if report_fraction:
            # Only the primary comparison uses a common head for both endpoints.
            if not (gap > 0).all():
                raise ValueError("The bootstrap reference gap crosses zero")
            yield arm + "_fraction", (d[arm] - d["off"]) / gap
    yield "from_5_minus_from_6", d["from_5"] - d["from_6"]
    yield "from_6_minus_from_7", d["from_6"] - d["from_7"]
    yield "normal_minus_without_5", d["normal"] - d["without_5"]
    yield (
        "block_5_interaction",
        (d["from_5"] - d["from_6"]) - (d["normal"] - d["without_5"]),
    )
    for i in (6, 0):
        ref = "from_6" if i == 6 else "normal"
        prefix = f"edit_{i}_"
        m, cz = d[prefix + "m"], d[prefix + "cz"]
        yield prefix + "m_minus_cz", m - cz
        yield prefix + "m_minus_unedited", m - d[ref]
        yield prefix + "cz_minus_unedited", cz - d[ref]
    yield (
        "extra_gap_in_recovery",
        (d["edit_6_m"] - d["edit_6_cz"]) - (d["edit_0_m"] - d["edit_0_cz"]),
    )


def threshold_scores(model, pairs, batch):
    matrices = []
    for arm in CALIBRATED:
        cm = pairs[f"{model}_{arm}_calibrated"]
        fixed = batch[arm]["cm"]
        assert np.array_equal(
            cm.reshape(-1, 2, 2).sum(2), fixed.reshape(-1, 2, 2).sum(2)
        )
        matrices.extend((fixed, cm, batch[arm]["refit"]))
    totals = weights(3669) @ np.hstack(matrices).astype(float)
    for i, arm in enumerate(CALIBRATED):
        zero, tuned, refit = (
            iou(totals[:, j : j + 4]) for j in range(12 * i, 12 * i + 12, 4)
        )
        gain = band(tuned - zero)
        yield {
            "model": model,
            "arm": arm,
            "cutoff": float(pairs[f"{model}_{arm}_cutoff"]),
            "train_miou": round(float(pairs[f"{model}_{arm}_train_miou"]), 7),
            "fixed": round(float(zero[0]), 7),
            "calibrated": round(float(tuned[0]), 7),
            "refit": round(float(refit[0]), 7),
            "calibrated_minus_fixed": gain["estimate"],
            "low": gain["low"],
            "high": gain["high"],
        }


def summarize(pairs):
    scores, subsets, effects, correlations = [], [], [], []
    shuffles, thresholds = [], []
    for model in names:
        batch = {arm: {f: pairs[f"{model}_{arm}_{f}"] for f in FIELDS} for arm in ARMS}
        data = measures(batch)
        thresholds.extend(threshold_scores(model, pairs, batch))
        for readout in ("miou", "miou_refit"):
            correlations.extend(associations(model, data, readout))
        for arm, active, mode in all_conditions():
            for i, values in enumerate(batch[arm]["shuffle"]):
                floor = batch["off"]["shuffle"][i]
                full = batch["normal"]["shuffle"][i]
                normalized = (values - floor) / (full - floor)
                shuffles.append(
                    {
                        "model": model,
                        "arm": arm,
                        "seed": FIRST_SEED + i,
                        "batch": round(float(values[0]), 9),
                        "image": round(float(values[1]), 9),
                        "batch_normalized": round(float(normalized[0]), 9),
                        "image_normalized": round(float(normalized[1]), 9),
                    }
                )
            scores.append(
                {
                    "model": model,
                    "arm": arm,
                    "active_blocks": " ".join(map(str, active)) or "off",
                    "edit": mode if mode is not None else "unedited",
                    **{k: round(float(v), 9) for k, v in data[arm].items()},
                }
            )
        # The same whole-image weights apply to every column of the count matrix.
        for label, span in SETS.items():
            held_fixed = {}
            for readout, key in (("miou", "cm"), ("miou_refit", "refit")):
                counts = np.hstack([batch[a][key][span] for a in ARMS]).astype(float)
                meta = {
                    "model": model,
                    "readout": readout,
                    "subset": label,
                    "n": len(counts),
                }
                pooled = weights(len(counts)) @ counts
                d = {
                    arm: iou(pooled[:, 4 * i : 4 * i + 4]) for i, arm in enumerate(ARMS)
                }
                for arm, vector in d.items():
                    subsets.append({**meta, "arm": arm, **band(vector)})
                for contrast, vector in contrasts(d, report_fraction=key == "cm"):
                    unit = (
                        "fraction" if contrast.endswith("_fraction") else "miou_points"
                    )
                    effects.append(
                        {**meta, "contrast": contrast, "unit": unit, **band(vector)}
                    )
                    if contrast in ("normal_minus_off", "edit_6_m_minus_cz"):
                        if key == "cm":
                            held_fixed[contrast] = vector
                        else:
                            effects.append(
                                {
                                    **meta,
                                    "readout": "fixed_minus_refit",
                                    "contrast": contrast,
                                    "unit": unit,
                                    **band(held_fixed[contrast] - vector),
                                }
                            )
    write("onset_scores", scores)
    write("onset_subsets", subsets)
    write("onset_effects", effects)
    write("onset_associations", correlations)
    write("onset_shuffles", shuffles)
    write("onset_thresholds", thresholds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--from-pairs", action="store_true", help="use published measurements"
    )
    if not parser.parse_args().from_pairs:
        export()
    with np.load("onset_pairs.npz", allow_pickle=False) as results:
        assert len(results.files) == len(names) * (
            len(ARMS) * len(FIELDS) + 3 * len(CALIBRATED)
        )
        summarize(results)
